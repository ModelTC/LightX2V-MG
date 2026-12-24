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

"""SmoothQuant W8A8 multi-head MoE on MATE ragged grouped GEMMs.

The gather is fused into the activation quantization, which writes the rows padded to the tile; the hidden's SwiGLU7 and quantization run
in the Gate/Up GEMM's epilogue for the expert shapes ``gate_up_swiglu7_fp8_moe`` builds and in Triton otherwise; so
nothing but the GEMMs and one weighted gather back to the tokens walks the routed activation."""

import itertools
import os
from typing import Optional

import numpy as np
import torch
import triton
import triton.language as tl
from mate.gemm import ragged_m_moe_gemm_8bit

from lightx2v.models.networks.magi2_s5000.ops.common.fp8_quant import gather_quant_fp8, swiglu7_quant_fp8
from lightx2v.models.networks.magi2_s5000.ops.common.mh_moe_route import flash_mh_moe_global_sort
from lightx2v.models.networks.magi2_s5000.ops.musa import gate_up_swiglu7_fp8_moe

_ALIGNMENT_M = 256
# Routed rows reach millions on long videos; staging all of them through both GEMMs at once outgrows an 80 GB
# card, and one GEMM operand may not reach the 2**31-byte TME descriptor limit either.
_CHUNK_ROWS = 1 << 18
_TME_BYTES = 1 << 31
# Routed rows of one W8A8 call: what the layer keeps of each (its BF16 Down output for the combine, ~0.6 KB with the
# routing) comes to ~2.5 GiB, under window_dsa's own transient (3.9 GiB on a 10 s MoE SR layer), in two calls at
# 10 s rather than a 32K-token chunk's 19: S5000's experts 90 ms a layer to 62.
_W8A8_MAX_ROWS = 1 << 22


def _padded(rows: int) -> int:
    return (rows + _ALIGNMENT_M - 1) // _ALIGNMENT_M * _ALIGNMENT_M


def _chunk_rows(row_bytes: int) -> int:
    """Padded rows a chunk holds at most, whole tiles: :data:`_CHUNK_ROWS`, fewer where the widest operand's
    ``row_bytes`` would take that many rows to the TME limit."""
    return max(_ALIGNMENT_M, min(_CHUNK_ROWS, (_TME_BYTES - 1) // row_bytes) // _ALIGNMENT_M * _ALIGNMENT_M)


def _expert_chunks(offsets: list[int], max_rows: int) -> list[tuple[int, list[int]]]:
    """Cut the routed rows, packed by expert at host ``offsets``, into chunks of at most ``max_rows`` (whole tiles)
    rows once each expert is padded to the tile: per chunk its first expert and its experts' row bounds. A chunk holds
    consecutive experts; one with more rows is cut into pieces of ``max_rows`` alone, the rest leading the next chunk."""
    chunks, first, bounds, rows = [], 0, [offsets[0]], 0
    for expert in range(len(offsets) - 1):
        start, stop = bounds[-1], offsets[expert + 1]
        while rows + _padded(stop - start) > max_rows:
            if rows:
                chunks.append((first, bounds))
                first, bounds, rows = expert, [start], 0
            else:
                chunks.append((expert, [start, start + max_rows]))
                start += max_rows
                first, bounds = expert, [start]
        bounds.append(stop)
        rows += _padded(stop - start)
    chunks.append((first, bounds))
    return chunks


# MAGI2_MOE_FAST_LAYOUT (default on): the layer's padded expert offsets come back from the GPU with the routed ones in
# the one host sync the layer takes, and the chunks are cut a searchsorted a chunk instead of a Python step an
# expert, so the GPU waits less on the host between the routing and the expert GEMMs (the same layout and tiles).
_FAST_LAYOUT = os.environ.get("MAGI2_MOE_FAST_LAYOUT", "1") == "1"


def _expert_chunks_np(padded: np.ndarray, max_rows: int) -> Optional[list[tuple[int, list[int]]]]:
    """:func:`_expert_chunks` of padded offsets in which no expert outgrows a chunk (None otherwise): each chunk runs
    to the last offset within ``max_rows`` of its first, as the greedy cut does."""
    if len(padded) < 2 or int(np.diff(padded).max()) > max_rows:
        return None
    experts, chunks, first = len(padded) - 1, [], 0
    while True:
        last = int(np.searchsorted(padded, padded[first] + max_rows, side="right")) - 1
        if last >= experts:
            chunks.append((first, padded[first:].tolist()))
            return chunks
        chunks.append((first, padded[first : last + 1].tolist()))
        first = last


def _padded_layout_fast(
    expert_offsets: torch.Tensor, expert_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """:func:`_padded_layout` from the device offsets alone: the padded offsets are summed on the GPU and read back
    with the routed ones in one sync; returns the padded offsets on the host as an array."""
    counts = expert_offsets[1:] - expert_offsets[:-1]
    padded_dev = torch.zeros_like(expert_offsets, dtype=torch.int64)
    torch.cumsum((counts + _ALIGNMENT_M - 1) // _ALIGNMENT_M * _ALIGNMENT_M, 0, out=padded_dev[1:])
    padded = padded_dev.cpu().numpy()
    total = int(padded[-1])
    rows = torch.arange(expert_ids.numel(), device=expert_ids.device)
    dest = padded_dev[expert_ids] + rows - expert_offsets[expert_ids]
    source = torch.zeros(total, dtype=torch.long, device=expert_ids.device).index_copy_(0, dest, rows)
    token_experts = torch.full((total,), -1, dtype=torch.int32, device=expert_ids.device)
    return dest, source, token_experts.index_copy_(0, dest, expert_ids), padded


def _padded_layout(
    expert_offsets: torch.Tensor, offsets: list[int], expert_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
    """Every expert's rows padded to the GEMM tile once for the whole layer, rather than around each GEMM: where each
    packed row lands, the packed row each padded row reads (row 0 for padding), the padded rows' experts (-1 for
    padding) and the padded expert offsets."""
    counts = np.diff(offsets)
    padded = np.concatenate([[0], np.cumsum(-(-counts // _ALIGNMENT_M) * _ALIGNMENT_M)])
    rows = torch.arange(expert_ids.numel(), device=expert_ids.device)
    dest = torch.from_numpy(padded).to(expert_ids.device)[expert_ids] + rows - expert_offsets[expert_ids]
    source = torch.zeros(int(padded[-1]), dtype=torch.long, device=expert_ids.device).index_copy_(0, dest, rows)
    token_experts = torch.full((int(padded[-1]),), -1, dtype=torch.int32, device=expert_ids.device)
    return dest, source, token_experts.index_copy_(0, dest, expert_ids), padded.tolist()


def _fused_tiles(
    chunks: list[tuple[int, list[int]]], device: torch.device, pinned: bool = False
) -> list[tuple[torch.Tensor, ...]]:
    """:func:`gate_up_swiglu7_fp8_moe.tiles` of each of :func:`_expert_chunks`' chunks."""
    spans = list(itertools.accumulate((len(bounds) for _, bounds in chunks), initial=0))
    all_bounds = [row for _, bounds in chunks for row in bounds]
    return gate_up_swiglu7_fp8_moe.tiles(all_bounds, [(s, e - 1) for s, e in zip(spans, spans[1:])], device, pinned)


@triton.jit(do_not_specialize=["num_tokens"])
def _combine_kernel(
    down_ptr, probs_ptr, slot_ptr, out_ptr, num_tokens, num_heads, D: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr
):
    """``out[s, h] = sum_k probs[r] * down[r]`` over the routed rows ``r = slot[h, s, k]`` of each token head."""
    target = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = target < num_tokens * num_heads
    route = ((target % num_heads) * num_tokens + target // num_heads) * K
    cols = tl.arange(0, D)
    acc = tl.zeros((BLOCK, D), tl.float32)
    for k in tl.static_range(K):
        row = tl.load(slot_ptr + route + k, mask=mask, other=0)
        prob = tl.load(probs_ptr + row, mask=mask, other=0.0)
        acc += prob[:, None] * tl.load(down_ptr + row[:, None] * D + cols[None, :], mask=mask[:, None], other=0.0).to(
            tl.float32
        )
    tl.store(out_ptr + target[:, None] * D + cols[None, :], acc.to(out_ptr.dtype.element_ty), mask=mask[:, None])


def _combine(
    down: torch.Tensor,
    probs: torch.Tensor,
    order: torch.Tensor,
    x: torch.Tensor,
    top_k: int,
    dest: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Sum each token head's ``top_k`` routed rows in FP32; a gather, so no atomics and no zero-filled output.
    ``dest``: where each routed row sits in ``down``, if not in sorted order."""
    num_tokens, num_heads, d_head = x.shape
    slot = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=order.device))
    if dest is not None:
        probs = probs.new_zeros(down.shape[0]).index_copy_(0, dest, probs)
        slot = dest[slot]
    out = torch.empty(num_tokens, num_heads, d_head, dtype=x.dtype, device=x.device)
    grid = (triton.cdiv(num_tokens * num_heads, 4),)
    _combine_kernel[grid](down, probs, slot, out, num_tokens, num_heads, D=d_head, K=top_k, BLOCK=4)
    return out


def _unit_scale(rows: int, k: int, device: torch.device) -> torch.Tensor:
    """Per-128-block activation scales of 1: SmoothQuant folded them into the quantization already."""
    return torch.ones(rows, k // 128, dtype=torch.float32, device=device)

@torch.no_grad()
def convert_w8a8_moe_layout_to_mate_(state: dict[str, torch.Tensor]) -> None:
    """Reorder FP8 bytes in place, one expert at a time, into the (N, K) operands MATE's ragged GEMM reads.

    Gate/Up tiles [N/32, K, 32, 2] become [2, N, K] (gate rows, then up rows) and Down [K, N] becomes [N, K]; the
    shapes ``gate_up_swiglu7_fp8_moe`` covers are packed further for it. Only the MATE backend uses this order and
    nothing converts it back.
    """
    gate_up, down = (getattr(state[name], "_local_tensor", state[name]).view(torch.uint8) for name in ("Wgu_fp8", "Wd_fp8"))
    _, num_tiles, d_head, _ = gate_up.shape
    for gu, d in zip(gate_up, down):
        gu.copy_(gu.view(num_tiles, d_head, 32, 2).permute(3, 0, 2, 1).contiguous().view_as(gu))
        d.copy_(d.mT.contiguous().view_as(d))
    if gate_up_swiglu7_fp8_moe.supported(d_head, num_tiles * 32):
        gate_up_swiglu7_fp8_moe.pack_(gate_up, down, d_head, num_tiles * 32)



def mate_mh_moe_w8a8_static(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    Wgu_fp8: torch.Tensor,
    Wd_fp8: torch.Tensor,
    div_x: torch.Tensor,
    out_g: torch.Tensor,
    out_u: torch.Tensor,
    mul_h: torch.Tensor,
    out_d: torch.Tensor,
    *,
    num_experts: int,
) -> torch.Tensor:
    """SmoothQuant W8A8 experts on weights :func:`convert_w8a8_moe_layout_to_mate_` reordered."""
    gather_ids, probs, expert_offsets, order = flash_mh_moe_global_sort(
        topk_probs, topk_indices, num_experts, with_order=True, per_head_ids=_PER_HEAD_IDS
    )
    rows = gather_ids.numel()
    if rows == 0:
        return torch.zeros_like(x)
    num_flat_experts, d_expert, d_head = Wd_fp8.shape
    up_gate = Wgu_fp8.view(num_flat_experts, 2 * d_expert, d_head)
    down_weight = Wd_fp8.view(num_flat_experts, d_head, d_expert)
    # SmoothQuant folds div_x and mul_h into the activation quantization, so A needs no scale and each expert's
    # static output scales fill its weight-scale blocks.
    up_gate_scale = torch.stack([out_g, out_u], dim=1).repeat_interleave(d_expert // 128, dim=1)
    up_gate_scale = up_gate_scale[..., None].expand(-1, -1, d_head // 128).contiguous()
    down_scale = out_d[:, None, None].expand(-1, d_head // 128, d_expert // 128).contiguous()

    expert_ids = torch.searchsorted(expert_offsets, torch.arange(rows, device=x.device), right=True) - 1
    expert_ids = expert_ids.to(torch.int32)
    head_ids = expert_ids // num_experts
    # convert_w8a8_moe_layout_to_mate_ packed these shapes' weights for the fused kernel.
    fused = gate_up_swiglu7_fp8_moe.supported(d_head, d_expert)
    # The widest operand: the FP8 hidden the fused kernel writes, else the BF16 Gate/Up output; or Down's output.
    hidden_bytes = d_expert if fused else 2 * d_expert * x.element_size()
    max_rows = _chunk_rows(max(hidden_bytes, d_head * x.element_size()))
    # The whole layer on padded rows: the gather writes them, both GEMMs and SwiGLU7 read them as they are. The
    # fused kernel's 256-row tiles are the padding's, so it runs the same tiles on them as on packed rows.
    chunks = None
    if _FAST_LAYOUT:
        dest, source, token_experts, padded_np = _padded_layout_fast(expert_offsets, expert_ids)
        chunks = _expert_chunks_np(padded_np, max_rows)
        padded = padded_np.tolist() if chunks is None else None
    else:
        dest, source, token_experts, padded = _padded_layout(expert_offsets, expert_offsets.tolist(), expert_ids)
    padded_experts = expert_ids[source]
    down = torch.empty(len(source), d_head, dtype=x.dtype, device=x.device)
    if chunks is None:
        chunks = _expert_chunks(padded, max_rows)
    # The fast layout builds the tiles once the first chunk's gather is queued, so the host works while the GPU
    # gathers, and uploads them from pinned memory without waiting on the stream.
    chunk_tiles = _fused_tiles(chunks, x.device) if fused and not _FAST_LAYOUT else None
    for i, (first, bounds) in enumerate(chunks):
        start, stop, last = bounds[0], bounds[-1], first + len(bounds) - 1
        if start == stop:
            continue
        routed = source[start:stop]
        a = gather_quant_fp8(x, gather_ids[routed], head_ids[routed], padded_experts[start:stop], div_x)
        if fused and chunk_tiles is None:
            chunk_tiles = _fused_tiles(chunks, x.device, pinned=True)
        if chunk_tiles is not None:
            hidden = torch.empty(stop - start, d_expert, dtype=torch.float8_e4m3fn, device=x.device)
            gate_up_swiglu7_fp8_moe.run(
                a, up_gate[first:last], chunk_tiles[i], out_g[first:last], out_u[first:last], mul_h[first:last], hidden
            )
        else:
            gate_up = torch.empty(stop - start, 2 * d_expert, dtype=x.dtype, device=x.device)
            _per_token_gemm_8bit(a, up_gate, up_gate_scale, token_experts[start:stop], gate_up)
            hidden = swiglu7_quant_fp8(gate_up, mul_h, padded_experts[start:stop])
            del gate_up
        _per_token_gemm_8bit(hidden, down_weight, down_scale, token_experts[start:stop], down[start:stop])
    return _combine(down, probs, order, x, topk_indices.shape[-1], dest)



# The routed experts' ids come from mh_moe_topk, per-head [0, E) on both of its paths. MAGI2_MOE_CHECK_IDS=1 restores
# flash_mh_moe_global_sort's range check (one host sync a layer).
_PER_HEAD_IDS = os.environ.get("MAGI2_MOE_CHECK_IDS", "0") != "1"

def _per_token_gemm_8bit(
    a: torch.Tensor, b: torch.Tensor, b_scale: torch.Tensor, token_experts: torch.Tensor, out: torch.Tensor
) -> None:
    """fp8 ``a`` (M, K) @ ``b[token_experts[m]]`` (N, K).T into ``out`` on rows padded to the tile; rows of expert -1
    are padding, whose ``out`` rows nothing reads."""
    ragged_m_moe_gemm_8bit(
        input_a=(a, _unit_scale(a.shape[0], a.shape[1], a.device)),
        input_b=(b, b_scale),
        ragged_tokens_info=token_experts,
        out=out,
        gemm_mode="per_token",
        backend="mutlass",
        alignment_m=_ALIGNMENT_M,
        major_a_mode="K",
        major_b_mode="K",
        scale_granularity_mnk=(1, 128, 128),
    )
