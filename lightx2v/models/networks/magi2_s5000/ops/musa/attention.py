# Copyright (c) 2025 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import collections
import contextlib
import os
from bisect import bisect_left
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from ..common.attn_dense_rect import find_dense_rect, in_dense_rect, merge_dense_rect
from ..common.composed_attention import gathered_index_sparse_attn

# Gathered key rows per fused SDPA call of flex_attn: bounds its key/value copies.
KEY_ROWS = 1 << 20
# Keys a dense rect (common.attn_dense_rect) needs to leave the pages for muDNN's dense flash: with 64k and 640k frame rows,
# 3,072 condition keys lose 1.8% and 0.4% split off, 4,096 gain 0.5% and 0.8%, 6,144 3.9% and 3.2%, 65,408 (a long
# SR's LR stream and references) 13.7%.
DENSE_RECT_MIN_KEYS = 4096
_PLAN_CACHE: "collections.OrderedDict[tuple, tuple]" = collections.OrderedDict()
# A tile plan holds its request's page table on the device: 96-147 MiB for a 1080p clip, as its rows are query tiles
# and its columns the clip's key tiles. Bound the cache by what the plans hold rather than by their number (16 plans
# left 1.3 GiB of finished requests' tables on an S5000 card after five requests, with the base step's peak 5 GiB
# short of the card); a request reuses its newest plans, which the budget keeps.
PLAN_CACHE_BYTES = 256 * 2**20
# Rows per tile of flex_attn's paged path: the KV page size of MATE's paged FlashAttention, which loads a page
# through the TME only at the size its kernel tiles keys by (64 for bf16, 128 for fp8), and row by row otherwise.
TILE = 64
# Rows of a query tile. Every row between two q-range boundaries attends the same keys, so a tile may hold all of
# them: the longer it is, the fewer times its key tiles are read, until too few tiles are left to fill the device.
Q_TILE = 256
# Rows per program of the [rows, head_dim] epilogue kernels: MUSA's Triton runs such a tile ~3x faster at 32 rows a
# warp than at fewer.
ROWS = 128
# Page rows per program of the key/value page copy, 16 a warp: ~3.2x torch_musa's zeros + index_copy_ of both.
PAGE_BLOCK = 64


def fold_sinks(output: torch.Tensor, lse: torch.Tensor, sink: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
    """A sink-free attention's output and lse with the ``sink`` logits counted: they only enlarge each row's softmax
    denominator, so the output is rescaled in place (in fp32) by ``exp(lse - logaddexp(lse, logsumexp(sink)))`` and
    that logaddexp is the lse."""
    if sink is None:
        return output, lse
    total = torch.logaddexp(lse, torch.logsumexp(sink.float(), dim=0))
    return output.mul_(torch.exp(lse - total)[..., None]), total


@triton.jit(do_not_specialize=["tokens"])
def _scale_store_kernel(
    o, scale, y, tokens, s_scale, HAS_SCALE: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr
):
    """``y`` = ``o`` (tokens, heads, D) times ``scale`` (heads, tokens) in FP32, as torch's ``o * scale`` rounds."""
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = row < tokens * H
    d = tl.arange(0, D)[None, :]
    x = tl.load(o + row[:, None] * D + d, mask=mask[:, None], other=0.0).to(tl.float32)
    if HAS_SCALE:
        x *= tl.load(scale + row % H * s_scale + row // H, mask=mask, other=0.0)[:, None]
    tl.store(y + row[:, None] * D + d, x.to(y.dtype.element_ty), mask=mask[:, None])


def _range_plan(q_ranges: torch.Tensor, k_ranges: torch.Tensor) -> list:
    """Cut the q axis at every range boundary; each segment attends the union of the k ranges of the rectangles
    covering it, the flex fallback's mask. Segments of equal (q_len, k_len) share one call of at most ``KEY_ROWS``
    keys: ``(q_len, k_len, q_starts, k_starts, k_lens)`` per call."""
    rects = [(*q, *k) for q, k in zip(q_ranges.tolist(), k_ranges.tolist()) if q[1] > q[0] and k[1] > k[0]]
    cuts = sorted({b for r in rects for b in r[:2]})
    seg_k = collections.defaultdict(list)
    for q_start, q_end, k_start, k_end in rects:
        for i in range(bisect_left(cuts, q_start), bisect_left(cuts, q_end)):
            seg_k[i].append((k_start, k_end))
    buckets = collections.defaultdict(list)
    for i, ks in seg_k.items():
        union = []
        for a, b in sorted(ks):
            if union and a <= union[-1][1]:
                union[-1][1] = max(union[-1][1], b)
            else:
                union.append([a, b])
        buckets[cuts[i + 1] - cuts[i], sum(b - a for a, b in union)].append((cuts[i], union))
    plan, device = [], q_ranges.device
    for (q_len, k_len), segs in buckets.items():
        step = max(1, KEY_ROWS // k_len)
        for chunk in (segs[c : c + step] for c in range(0, len(segs), step)):
            k_starts, k_lens = torch.tensor([(a, b - a) for _, union in chunk for a, b in union], device=device).T
            plan.append((q_len, k_len, torch.tensor([s for s, _ in chunk], device=device), k_starts, k_lens))
    return plan


def _tile_plan(
    q_ranges: torch.Tensor, k_ranges: torch.Tensor, rows: int, types: Optional[torch.Tensor], k_rows: Optional[int] = None
):
    """Cut the ``k_rows`` keys (default ``rows``) into key tiles (at every range boundary and every ``TILE`` rows) and the ``rows``
    queries into query tiles (at every q-range boundary and every ``Q_TILE`` rows); query tile ``i`` attends the key
    tiles of the union of its rectangles' keys, as the KV pages of sequence ``i``. The query tiles at the end that
    attend every key tile (the audio/text) are left to one dense call. None unless the masks are full and every row
    has keys. Returns the token of each page row (-1 for padding), the paged and dense calls' arguments, the row the
    dense one starts at and the dense rect (:func:`find_dense_rect`) left out of the pages, or None: built once, as a
    host-to-device copy waits for the stream."""
    if types is not None and bool(types.any()):
        return None
    k_rows = rows if k_rows is None else k_rows
    rects = [(*q, *k) for q, k in zip(q_ranges.tolist(), k_ranges.tolist()) if q[1] > q[0] and k[1] > k[0]]
    dense_rect = find_dense_rect(rects, DENSE_RECT_MIN_KEYS)
    plan = None if dense_rect is None else _plan_rects([r for r in rects if not in_dense_rect(r, dense_rect)], rows, k_rows)
    if plan is None:
        plan, dense_rect = _plan_rects(rects, rows, k_rows), None
    if plan is None:
        return None
    return [t.to(q_ranges.device) if isinstance(t, torch.Tensor) else t for t in (*plan, dense_rect)]


def _plan_rects(rects: list, rows: int, k_rows: int) -> Optional[list]:
    """:func:`_tile_plan` of these (q_start, q_end, k_start, k_end) rectangles, on the host."""
    # Queries of other rows than the keys' (a row range of the sequence) have bounds in their own coordinates.
    cuts = sorted({0, k_rows, *(b for r in rects for b in (r if k_rows == rows else r[2:]))})
    if cuts[-1] != k_rows:
        return None
    bounds = [s for a, b in zip(cuts[:-1], cuts[1:]) for s in range(a, b, TILE)] + [k_rows]
    q_cuts = sorted({0, rows, *(b for r in rects for b in r[:2])})
    q_bounds = [s for a, b in zip(q_cuts[:-1], q_cuts[1:]) for s in range(a, b, Q_TILE)] + [rows]
    keys = [set() for _ in q_bounds[:-1]]
    for q_start, q_end, k_start, k_end in rects:
        tiles = range(bisect_left(bounds, k_start), bisect_left(bounds, k_end))
        for i in range(bisect_left(q_bounds, q_start), bisect_left(q_bounds, q_end)):
            keys[i].update(tiles)
    if not all(keys):
        return None
    pages = len(bounds) - 1
    paged = len(keys)
    while paged and len(keys[paged - 1]) == pages:
        paged -= 1
    lens = [b - a for a, b in zip(bounds[:-1], bounds[1:])]
    q_lens = [b - a for a, b in zip(q_bounds[:-1], q_bounds[1:])]
    index = torch.tensor([i * TILE + r for i, n in enumerate(lens) for r in range(n)], dtype=torch.long)
    src = torch.full((pages * TILE,), -1, dtype=torch.int32)
    src[index] = torch.arange(k_rows, dtype=torch.int32)
    # A key tile cut short by a range boundary would put zero keys amid a sequence, scoring 0: beside keys scoring far
    # below 0 they take nearly all of its softmax, and no rescale after it gets those keys' share back in fp32. So a
    # query tile reads its short tiles' keys packed into tail pages, last, where seqused_k masks the padding; query
    # tiles of the same short tiles share them.
    tails, tail_src, page_lists, used = {}, [], [], []
    for ks in keys[:paged]:
        full = [j for j in sorted(ks) if lens[j] == TILE]
        short = tuple(j for j in sorted(ks) if lens[j] < TILE)
        n = sum(lens[j] for j in short)
        if short and short not in tails:
            tails[short] = pages + sum(t.numel() for t in tail_src) // TILE
            tail_src.append(torch.cat([torch.arange(bounds[j], bounds[j + 1], dtype=torch.int32) for j in short]))
            tail_src.append(torch.full((-n % TILE,), -1, dtype=torch.int32))
        tail = list(range(tails[short], tails[short] + -(-n // TILE))) if short else []
        page_lists.append(full + tail)
        used.append(len(full) * TILE + n)
    src = torch.cat([src, *tail_src])
    table = torch.zeros(paged, max(map(len, page_lists), default=0), dtype=torch.int32)
    for i, page_list in enumerate(page_lists):
        table[i, : len(page_list)] = torch.tensor(page_list, dtype=torch.int32)
    used = torch.tensor(used, dtype=torch.int32)
    cu_q, split = torch.tensor(q_bounds[: paged + 1], dtype=torch.int32), q_bounds[paged]
    dense_cu_q, dense_cu_k = torch.tensor([0, rows - split], dtype=torch.int32), torch.tensor([0, k_rows]).int()
    return [src, cu_q, table, used, src.numel(), split, dense_cu_q, dense_cu_k, max(q_lens[:paged], default=1)]


def _store_rows(out, lse, sink_lse, y, y_lse):
    """A MATE call's ``out`` [tokens, heads, D] / ``lse`` [heads, tokens] into ``y`` / ``y_lse`` [tokens, heads],
    counting the sinks (``sink_lse``, their logsumexp per head) in the softmax in the pass that stores it."""
    tokens, heads, dim = out.shape
    lse = lse[:, :tokens]
    if sink_lse is None:
        y.copy_(out)
        y_lse.copy_(lse.T)
        return
    total = torch.logaddexp(lse, sink_lse[:, None])
    scale = torch.exp(lse - total)
    assert out.is_contiguous() and scale.stride(1) == 1
    _scale_store_kernel[(triton.cdiv(tokens * heads, ROWS),)](
        out, scale, y, tokens, scale.stride(0), HAS_SCALE=True, H=heads, D=dim, BLOCK=ROWS, num_warps=ROWS // 32
    )
    y_lse.copy_(total.T)


@triton.jit(do_not_specialize=["page_rows"])
def _pages_kernel(src, k, v, pk, pv, page_rows, s_k, s_v, H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr):
    """Key and value pages [page_rows, H, D]: page row ``r`` holds token ``src[r]``'s key and value, zeros where
    ``src[r]`` is -1."""
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    inside = row < page_rows
    s = tl.load(src + row, mask=inside, other=-1).to(tl.int64)
    keep = (s >= 0)[:, None]
    d = tl.arange(0, D)[None, :]
    for h in tl.static_range(H):
        to = row[:, None] * (H * D) + h * D + d
        tl.store(pk + to, tl.load(k + s[:, None] * s_k + h * D + d, mask=keep, other=0.0), mask=inside[:, None])
        tl.store(pv + to, tl.load(v + s[:, None] * s_v + h * D + d, mask=keep, other=0.0), mask=inside[:, None])


def _plan_bytes(value, seen: set) -> int:
    """How much memory the tensors reachable from a cache entry hold, each counted once."""
    if isinstance(value, torch.Tensor):
        if id(value) in seen:
            return 0
        seen.add(id(value))
        return value.numel() * value.element_size()
    if isinstance(value, (list, tuple)):
        return sum(_plan_bytes(item, seen) for item in value)
    return 0


def _evict_plans() -> None:
    """Keep the cache under :data:`PLAN_CACHE_BYTES`, oldest plan first, the newest always kept."""
    while len(_PLAN_CACHE) > 1:
        seen: set = set()
        if sum(_plan_bytes(entry, seen) for entry in _PLAN_CACHE.values()) <= PLAN_CACHE_BYTES:
            return
        _PLAN_CACHE.popitem(last=False)


def _cached(fn, *args):
    """Every layer of a step sees the same range tensors and every step of a request equal ones: a plan is found by
    the tensors' addresses (held, so they are not recycled), else by their contents, else built. Those the budget
    keeps are a request's own plans; ``release_attention_plans`` drops them once it is answered."""
    tensors = [a for a in args if isinstance(a, torch.Tensor)]
    key = (fn.__name__, *((a.data_ptr(), a.numel()) if isinstance(a, torch.Tensor) else a for a in args))
    if key not in _PLAN_CACHE:
        content = (fn.__name__, *(a.cpu().numpy().tobytes() if isinstance(a, torch.Tensor) else a for a in args))
        if content not in _PLAN_CACHE:
            _PLAN_CACHE[content] = (fn(*args),)
        _PLAN_CACHE[key] = (_PLAN_CACHE[content][0], *tensors)
        _evict_plans()
    _PLAN_CACHE.move_to_end(key)
    return _PLAN_CACHE[key][0]


def _cached_range_plan(q_ranges: torch.Tensor, k_ranges: torch.Tensor) -> list:
    return _cached(_range_plan, q_ranges, k_ranges)


def _row_index(starts: torch.Tensor, lens: torch.Tensor, total: int) -> torch.Tensor:
    """Rows ``starts[i] .. starts[i] + lens[i]``, back to back."""
    offsets = (starts - (lens.cumsum(0) - lens)).repeat_interleave(lens, output_size=total)
    return torch.arange(total, device=starts.device) + offsets

def sdpa_flex_attn(query, key, value, q_ranges, k_ranges, attn_type_map=None, **_):
    """Range attention as batched TorchMUSA fused SDPA over gathered keys (see ``_range_plan``). Full masks only."""
    if attn_type_map is not None and bool(attn_type_map.any()):
        raise NotImplementedError("MUSA flex attention supports full (type 0) ranges only")
    heads, kv_heads, dim = query.shape[1], key.shape[1], query.shape[2]
    group = heads // kv_heads
    output = torch.zeros_like(query)
    output_lse = torch.full(query.shape[:2], float("-inf"), device=query.device)
    for q_len, k_len, q_starts, k_starts, k_lens in _cached_range_plan(q_ranges, k_ranges):
        n = q_starts.numel()
        q_idx = _row_index(q_starts, torch.full_like(q_starts, q_len), n * q_len)
        k_idx = _row_index(k_starts, k_lens, n * k_len)
        # Query heads sharing a KV head become extra query rows, so GQA copies no keys.
        q = query[q_idx].view(n, q_len, kv_heads, group, dim).permute(0, 2, 3, 1, 4).reshape(n, kv_heads, -1, dim)
        k, v = (t[k_idx].view(n, k_len, kv_heads, dim).transpose(1, 2).contiguous() for t in (key, value))
        out, lse, *_ = torch.ops.aten._scaled_dot_product_attention_flash_musa(q, k, v, None, 0.0, False, scale=dim**-0.5)
        output[q_idx] = out.view(n, kv_heads, group, q_len, dim).permute(0, 3, 1, 2, 4).reshape(-1, heads, dim)
        output_lse[q_idx] = lse.view(n, kv_heads, group, q_len).permute(0, 3, 1, 2).reshape(-1, heads).float()
    return output, output_lse

def mate_flex_attn(query, key, value, q_ranges, k_ranges, attn_type_map=None, **kwargs):
    """Range attention as MATE's paged FlashAttention, query tile ``i`` attending its key tiles as the pages of
    sequence ``i``, and the rows attending every key as one dense call (see ``_tile_plan``);
    otherwise ``sdpa_flex_attn``."""
    return _mate_flex_attn(query, key, value, q_ranges, k_ranges, attn_type_map, None, **kwargs)

def mate_flex_attn_with_sink(query, key, value, q_ranges, k_ranges, attn_type_map, max_seqlen_q, sink):
    """``mate_flex_attn`` counting the sinks in the pass that already rescales its output, rather than in another
    (``fold_sinks``), which torch_musa's bf16-by-fp32 broadcast multiply makes five reads of the output long."""
    return _mate_flex_attn(query, key, value, q_ranges, k_ranges, attn_type_map, sink)


def _mate_flex_attn(query, key, value, q_ranges, k_ranges, attn_type_map, sink, **kwargs):
    plan = _cached(_tile_plan, q_ranges, k_ranges, query.shape[0], attn_type_map, key.shape[0])
    if plan is None:
        return fold_sinks(*sdpa_flex_attn(query, key, value, q_ranges, k_ranges, attn_type_map, **kwargs), sink)
    import mate

    src, cu_q, table, used, page_rows, split, dense_cu_q, dense_cu_k, max_q, dense_rect = plan
    tokens, heads, dim = query.shape
    sink_lse = None if sink is None else torch.logsumexp(sink.float(), dim=0)
    y, y_lse = torch.empty_like(query), query.new_empty(tokens, heads, dtype=torch.float32)
    if split < tokens:
        out, lse = mate.flash_attn_varlen_func(
            query[split:],
            key,
            value,
            cu_seqlens_q=dense_cu_q,
            cu_seqlens_k=dense_cu_k,
            max_seqlen_q=tokens - split,
            max_seqlen_k=key.shape[0],
            softmax_scale=dim**-0.5,
            return_softmax_lse=True,
        )[:2]
        _store_rows(out, lse, sink_lse, y[split:], y_lse[split:])
    if split:
        pages = key.new_empty(page_rows, *key.shape[1:]), value.new_empty(page_rows, *value.shape[1:])
        assert key.stride()[1:] == (dim, 1) and value.stride()[1:] == (dim, 1)
        _pages_kernel[(triton.cdiv(page_rows, PAGE_BLOCK),)](
            src,
            key,
            value,
            *pages,
            page_rows,
            key.stride(0),
            value.stride(0),
            H=key.shape[1],
            D=dim,
            BLOCK=PAGE_BLOCK,
            num_warps=PAGE_BLOCK // 16,
        )
        out, lse = mate.flash_attn_varlen_func(
            query[:split],
            *(p.view(-1, TILE, *key.shape[1:]) for p in pages),
            cu_seqlens_q=cu_q,
            max_seqlen_q=max_q,
            seqused_k=used,
            max_seqlen_k=table.shape[1] * TILE,
            page_table=table,
            softmax_scale=dim**-0.5,
            return_softmax_lse=True,
        )[:2]
        _store_rows(out, lse, sink_lse, y[:split], y_lse[:split])
    if dense_rect is not None:
        _merge_dense_rect(query, key, value, dense_rect, y, y_lse)
    return y, y_lse


def _merge_dense_rect(query, key, value, dense_rect, y, y_lse):
    """Rows ``[q_start, q_end)`` attending keys ``[k_start, k_end)`` as one fused SDPA call, merged into ``y`` /
    ``y_lse`` in place by lse; query heads sharing a KV head become extra query rows, as in ``sdpa_flex_attn``."""
    q_start, q_end, k_start, k_end = dense_rect
    tokens, heads, dim = q_end - q_start, query.shape[1], query.shape[2]
    kv_heads = key.shape[1]
    group = heads // kv_heads
    q = query[q_start:q_end].view(tokens, kv_heads, group, dim).permute(1, 2, 0, 3).reshape(1, kv_heads, -1, dim)
    k, v = (t[k_start:k_end].transpose(0, 1).unsqueeze(0) for t in (key, value))
    out, lse = _sdpa_flash(q, k, v, dim**-0.5)
    merge_dense_rect(y[q_start:q_end], y_lse[q_start:q_end], out[0], lse[0])


# MAGI2_SPARSE_FP8=1 (experimental, off by default, CHANGES NUMERICS): IndexSparse on e4m3 query / key / value,
# the query scaled per block and the key / value per tensor. The kernel is bound by the key / value rows it gathers,
# and FP8 halves them: S5000 1.9x the bf16 kernel on real 256-row blocks (297 against 158 TFLOP/s).
_SPARSE_FP8 = os.environ.get("MAGI2_SPARSE_FP8") == "1"
_E4M3_MAX = 448.0


def _to_e4m3(t: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return (t.float() / scale).to(torch.float8_e4m3fn)


# The key / value of the window_dsa call in progress, converted once for all of its IndexSparse calls:
# (key, value, key e4m3, value e4m3, key scale, value scale), matched by identity.
_fp8_kv = None


@contextlib.contextmanager
def fp8_sparse_kv(key: torch.Tensor, value: torch.Tensor):
    """Inside, IndexSparse calls on exactly ``key`` / ``value`` read one e4m3 copy of them (MAGI2_SPARSE_FP8)."""
    global _fp8_kv
    if not _SPARSE_FP8:
        yield
        return
    k_scale = key.abs().amax().float().clamp_min(1e-12) / _E4M3_MAX
    v_scale = value.abs().amax().float().clamp_min(1e-12) / _E4M3_MAX
    _fp8_kv = (key, value, _to_e4m3(key, k_scale), _to_e4m3(value, v_scale), k_scale, v_scale)
    try:
        yield
    finally:
        _fp8_kv = None


def mate_index_sparse_attn(query, key, value, rows, used=None):
    """MATE's paged FlashAttention gathering the keys itself: one key token a page, ``rows`` the page table of
    query block (= sequence) ``r``. Half the memory of the gather below and ~1.7x its speed, as the keys reach the
    kernel without a round trip through HBM."""
    import mate

    blocks, queries, dim = query.shape
    if blocks == 0:
        return sdpa_index_sparse_attn(query, key, value, rows, used)
    extra = {}
    q_in, k_in, v_in = query, key, value
    if _SPARSE_FP8:
        q_scale = query.abs().amax(dim=(1, 2)).float().clamp_min(1e-12) / _E4M3_MAX  # [blocks]
        q_in = _to_e4m3(query, q_scale.view(-1, 1, 1))
        if _fp8_kv is not None and key is _fp8_kv[0] and value is _fp8_kv[1]:
            k_in, v_in, k_scale, v_scale = _fp8_kv[2:]
        else:
            k_scale = key.abs().amax().float().clamp_min(1e-12) / _E4M3_MAX
            v_scale = value.abs().amax().float().clamp_min(1e-12) / _E4M3_MAX
            k_in, v_in = _to_e4m3(key, k_scale), _to_e4m3(value, v_scale)
        extra = dict(
            q_descale=q_scale.view(blocks, 1).contiguous(),
            k_descale=k_scale.view(1, 1).expand(blocks, 1).contiguous(),
            v_descale=v_scale.view(1, 1).expand(blocks, 1).contiguous(),
        )
    output, lse = mate.flash_attn_varlen_func(
        q_in.reshape(blocks * queries, 1, dim),
        *(t.reshape(-1, 1, *t.shape[1:]) for t in (k_in, v_in)),
        cu_seqlens_q=torch.arange(0, blocks * queries + 1, queries, device=query.device, dtype=torch.int32),
        max_seqlen_q=queries,
        seqused_k=used if used is not None else torch.full((blocks,), rows.shape[1], device=query.device, dtype=torch.int32),
        max_seqlen_k=rows.shape[1],
        page_table=rows,
        softmax_scale=dim**-0.5,
        return_softmax_lse=True,
        **extra,
    )[:2]
    return output.view(blocks, queries, -1).to(query.dtype), lse.T.reshape(blocks, queries)

def sdpa_index_sparse_attn(query, key, value, rows, used=None):
    """TorchMUSA fused SDPA over each block's gathered keys."""
    return gathered_index_sparse_attn(query, key, value, rows, used, flash=_sdpa_flash, key_rows=KEY_ROWS)


def _sdpa_flash(q, k, v, scale):
    return torch.ops.aten._scaled_dot_product_attention_flash_musa(q, k, v, None, 0.0, False, scale=scale)[:2]
