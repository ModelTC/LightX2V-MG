# Copyright (c) 2026 SandAI. All Rights Reserved.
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

"""``window_dsa`` attention of the MAGI-2 MoE SR and of the sparse MAGI-2 base, inference only.

Port of the training implementation's ``HybridWindowDSAHandler`` (the layout) and
``module_zoo.attn.dsa.hybrid`` (the attention). Video streams are the target video and every reference visual
chunk (the SR low-resolution stream, reference videos, reference images as 1-frame videos), each laid out in its own
3D window-block order:

    [target video V] [reference streams R] [dense tail D: text / audio / time tokens] [pad]

A video query attends its own-stream block window, the tile indexer's top-k over the other video keys of a pool,
and every dense key; tail queries attend every valid token. The window part (and every dense range) is one range
attention call with the sinks that returns its lse (``flex_attn_with_sink``); the top-k part is one IndexSparse call
on query tiles (``index_sparse_attn``); both merge by their lse.
"""

from __future__ import annotations

import bisect
import contextlib
import math
import os
from dataclasses import dataclass, replace
from fractions import Fraction
from typing import NamedTuple, Optional, Sequence

import torch
from torch import nn

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.config import INDEX_SPARSE_TILE_ROWS, TileIndexerConfig, WindowDSAConfig
from lightx2v.models.networks.magi2_s5000.ops.attention import (
    flex_attn_with_sink,
    index_sparse_attn,
    lse_merge_rows_,
    pair_split,
    paired_lse_merge,
    paired_lse_merge_rows_,
    threshold_candidates,
    topk_select,
)
from lightx2v.models.networks.magi2_s5000.ops.musa.attention import fp8_sparse_kv
from lightx2v.models.networks.magi2_s5000.ops.musa.lse_merge import fused_paired_lse_merge_rows_perm_
from lightx2v.models.networks.magi2_s5000.ops.common.indexer_features import project_relu, tile_relu_mean
from lightx2v.models.networks.magi2_s5000.ops.common.threshold_candidates import mask_window_
from lightx2v.models.networks.magi2_s5000.ops.common.topk_select import window_extent

# FFA IndexSparse runs on 128 x 128 tiles: a packed q tile fits in one.
_FFA_TILE = INDEX_SPARSE_TILE_ROWS
# pair_split hashes a key list into a shared-memory table of twice its length, of which S5000 launches a CTA with
# 128 KiB; longer lists take the unpaired path.
_PAIR_SPLIT_KEYS = 1 << 14
# MAGI2_SPARSE_KEEP_ORDER (default on): the paired sparse branch leaves its segments in longest-first order and the
# merge reads them there (_paired_segments_sorted), instead of gathering a pair-major copy of the queries and
# unpermuting both outputs; bit-equal.
_SPARSE_KEEP_ORDER = os.environ.get("MAGI2_SPARSE_KEEP_ORDER", "1") == "1"
# Key features per group the S5000 score filter (ops/musa/score_filter.py) is built for; others select chunked.
_SCORE_FILTER_FEATURES = frozenset({128})
# Bytes of one chunk of [tiles, pool keys] fp32 selection scores of one group; bounds the transient. A chunk's score
# GEMM reads all of the group's key features: at 512 MiB a 1080p MoE SR chunk's (87 tiles of every group) 790 MiB of
# them outweigh the scores it writes, and H200's selection is 14% faster at 2 GiB, S5000's 15%.
_SCORE_CHUNK_BYTES = 2 << 30
# Query rows of the tiles the sparse branch takes at a time: its packed queries, output and merge scale with it,
# not with the sequence (a 30 s SR rank's whole-sequence ones are about 10 GiB).
_SPARSE_CHUNK_ROWS = 1 << 18
# On 32 GiB SM120, the top-k workspace and FP32 query features can both peak inside the model forward.
_SM120_SCORE_CHUNK_BYTES = 128 << 20
_SM120_SPARSE_CHUNK_ROWS = 1 << 16
# Where a pool's scores take more than one chunk, SM120 selects by threshold instead: a row's threshold is its
# sampled key of rank m + _THRESHOLD_SIGMAS * sqrt(m) (m = k * _THRESHOLD_SAMPLE / P the sampled keys expected
# among its k largest), then the GEMM of every row goes a block of keys at a time, keeping each row's scores from
# the threshold up as candidates (~1.5 k of them, buffered for _THRESHOLD_CANDIDATES k), and the exact top-k of
# the candidates is the row's. The 128 MiB chunks of 65 tiles read a group's key features 80 times a 10 s MoE SR
# layer, the key blocks once a sparse chunk: 5090 selects a 10 s MoE SR layer in 70 ms instead of 92, in the same
# score memory. The scores are the same cuBLAS TF32 ones and so are the keys kept; rows the threshold leaves too
# few or too many candidates take the chunked selection. S5000 can keep the candidates in the score GEMM's
# epilogue (``threshold_candidates``, ``every_pool_by_threshold``) and write no scores, 25 ms instead of 30 a 10 s
# layer on random features; but on the model's own, in the 8-card S5000 SR, its kernel takes 34-44 ms a group and
# rows overflow their candidates into the per-row fallback, the selection 5.8 -> 14.9 s a 10 s request, so S5000
# keeps the chunked selection.
_THRESHOLD_SAMPLE, _THRESHOLD_SIGMAS, _THRESHOLD_CANDIDATES = 8192, 6.0, 3
# MAGI2_SELECT_THRESHOLD_MIN_KEYS=N (> 0): S5000 selects a pool of at least N keys by threshold, with the score
# filter in the GEMM's epilogue, instead of writing and re-reading every fp32 score (a 30 s MoE SR layer 625 ms a
# rank chunked, ~25 s of a 116 s SR step). Its scores are the chunked GEMM's bit for bit, so a list differs from the
# chunked one only where the k-th score ties (one key of 8192 in 0.3-0.5% of the lists; two chunked runs differ the
# same way in 0.1-0.2%). Measured on the 8-card S5000 at 1M: 30 s T2V SR 235.9 -> 229.9 s, the video 31.9 dB from
# the chunked run (two chunked runs: 18.2 dB); a 10 s SR's 514k-key pool selects faster chunked (79 ms against 90),
# so the default (0) keeps the chunked selection. A row's candidates are buffered for _MUSA_THRESHOLD_CANDIDATES k
# and the rows go _MUSA_THRESHOLD_ROWS a call to bound the buffers (2.7 GiB at 8192, 5 k).
# Measured on the 8-card S5000 (2026-12-07): 30 s T2V (1.53M-key SR pool) 469.2 -> 458.4 s, 20 s (1.02M keys)
# 259.6 -> 271.5 s. Only the measured faster side takes it: pools of 1.5M keys and up (30 s video, 1.53M keys);
# shorter videos keep the chunked selection unchanged.
_MUSA_THRESHOLD_MIN_KEYS = int(os.environ.get("MAGI2_SELECT_THRESHOLD_MIN_KEYS", "1500000") or 0)
# S5000's sample and margin: a 32768-key sample at 5 sigma keeps ~1.3 k candidates a row (8192 at 6 sigma: ~1.7 k),
# and the candidates' scattered writes cost the filter more than its GEMM (30 s SR, 8192 rows: 48 ms of 87); a
# 30 s SR layer 563 -> 513 ms, no fallback rows, with 4 k slots a row.
_MUSA_THRESHOLD_SAMPLE = int(os.environ.get("MAGI2_SELECT_THRESHOLD_SAMPLE", "32768"))
_MUSA_THRESHOLD_SIGMAS = float(os.environ.get("MAGI2_SELECT_THRESHOLD_SIGMAS", "5.0"))
_MUSA_THRESHOLD_CANDIDATES = int(os.environ.get("MAGI2_SELECT_THRESHOLD_CANDIDATES", "4"))
_MUSA_THRESHOLD_ROWS = int(os.environ.get("MAGI2_SELECT_THRESHOLD_ROWS", "8192"))
# MAGI2_SELECT_STATS=1: rank 0 prints each threshold selection's fallback rows (debug; syncs).
_SELECT_STATS = os.environ.get("MAGI2_SELECT_STATS") == "1"
# MAGI2_SELECT_SHAPES=1: rank 0 prints each new selection shape once (tiles, groups, pool keys, k, path). Debug.
_SELECT_SHAPES = os.environ.get("MAGI2_SELECT_SHAPES") == "1"
_select_shapes_seen: set = set()


# ---------------------------------------------------------------------------
# Stream geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairedStream:
    """A condition stream aligned with the target (the SR LR stream); ``[start, end)`` is one of the reference
    streams. ``scale`` is target tokens per stream token per axis: an int time scale (2 double fps, 1 same fps) and
    exact ``Fraction`` spatial scales (target latent / LR latent)."""

    start: int
    end: int
    grid: tuple[int, int, int]
    scale: tuple[int, Fraction, Fraction]


@dataclass(frozen=True)
class _VideoStream:
    offset: int
    num_tokens: int
    grid: tuple[int, int, int]
    block_shape: tuple[int, int, int]
    # [NB, 2] int32 token ranges of the stream's window blocks, dispatched coords.
    block_ranges: torch.Tensor
    is_target: bool
    dense: bool


def _dim_block_sizes(size: int, block: int, device: torch.device) -> torch.Tensor:
    sizes = torch.full((math.ceil(size / block),), block, device=device, dtype=torch.int64)
    sizes[-1] = size - block * (sizes.numel() - 1)
    return sizes


def _block_ranges(grid: Sequence[int], block_sizes: Sequence[int], device: torch.device) -> torch.Tensor:
    t, h, w = (_dim_block_sizes(int(n), int(b), device) for n, b in zip(grid, block_sizes))
    sizes = (t[:, None, None] * h[None, :, None] * w[None, None, :]).flatten()
    ends = torch.cumsum(sizes, dim=0)
    return torch.stack([ends - sizes, ends], dim=1).to(torch.int32)


def _block_order(token_ids: torch.Tensor, grid: Sequence[int], block_sizes: Sequence[int]) -> torch.Tensor:
    """``token_ids`` of a (t, h, w) row-major grid reordered into [T, H, W] window-block order, (t, h, w) inside."""
    padded = tuple(math.ceil(n / b) * b for n, b in zip(grid, block_sizes))
    out = torch.full(padded, -1, dtype=torch.int64, device=token_ids.device)
    out[: grid[0], : grid[1], : grid[2]] = token_ids.view(*grid)
    bt, bh, bw = block_sizes
    out = out.view(padded[0] // bt, bt, padded[1] // bh, bh, padded[2] // bw, bw).permute(0, 2, 4, 1, 3, 5).flatten()
    return out[out != -1]


def build_block_window_runs(
    block_ranges: torch.Tensor, grid_shape: tuple[int, int, int], radius: tuple[int, int, int]
) -> torch.Tensor:
    """Window keys of every block of a block grid as contiguous token runs ``[NB, (2rt+1)(2rh+1), 2]`` int32.

    For a fixed key-block row (kt, kh) the blocks kw in [bw - rw, bw + rw] (clamped) are one run; rows outside the
    grid are (0, 0).
    """
    nt, nh, nw = grid_shape
    rt, rh, rw = radius
    b = torch.arange(nt * nh * nw, device=block_ranges.device, dtype=torch.int64)
    bt, bh, bw = b // (nh * nw), (b // nw) % nh, b % nw
    kw_lo, kw_hi = (bw - rw).clamp(min=0), (bw + rw).clamp(max=nw - 1)
    starts, ends = block_ranges[:, 0].to(torch.int64), block_ranges[:, 1].to(torch.int64)
    runs = []
    for dt in range(-rt, rt + 1):
        for dh in range(-rh, rh + 1):
            kt, kh = bt + dt, bh + dh
            ok = (kt >= 0) & (kt < nt) & (kh >= 0) & (kh < nh)
            row = (kt.clamp(0, nt - 1) * nh + kh.clamp(0, nh - 1)) * nw
            runs.append(torch.stack((torch.where(ok, starts[row + kw_lo], 0), torch.where(ok, ends[row + kw_hi], 0)), -1))
    return torch.stack(runs, dim=1).to(torch.int32).contiguous()


def _block_grid_ranges(
    block_ranges: torch.Tensor, grid_shape: tuple[int, int, int], radius: tuple[int, int, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """(q, k) ranges of the 3D block-grid window: one per (query block, neighbour block), in training
    ``BlockGridLocalAttn`` order (FFA merges a query block's ranges)."""
    nt, nh, nw = grid_shape
    rt, rh, rw = radius
    q_block = torch.arange(nt * nh * nw, device=block_ranges.device, dtype=torch.int64)
    q_t, q_h, q_w = q_block // (nh * nw), (q_block // nw) % nh, q_block % nw
    q_parts, k_parts = [], []
    for dt in range(-rt, rt + 1):
        for dh in range(-rh, rh + 1):
            for dw in range(-rw, rw + 1):
                kt, kh, kw = q_t + dt, q_h + dh, q_w + dw
                valid = (kt >= 0) & (kt < nt) & (kh >= 0) & (kh < nh) & (kw >= 0) & (kw < nw)
                idx = valid.nonzero().squeeze(1)
                if idx.numel() == 0:
                    continue
                q_parts.append(block_ranges[idx])
                k_parts.append(block_ranges[(kt * (nh * nw) + kh * nw + kw)[idx]])
    return _cat_ranges(q_parts, block_ranges.device), _cat_ranges(k_parts, block_ranges.device)


def _cat_ranges(parts: list[torch.Tensor], device: torch.device) -> torch.Tensor:
    parts = [p for p in parts if p.numel()]
    if not parts:
        return torch.empty((0, 2), device=device, dtype=torch.int32)
    return torch.cat(parts, dim=0).to(torch.int32).contiguous()


def _max_range_len(ranges: torch.Tensor) -> int:
    if ranges.numel() == 0:
        return 0
    return int((ranges[:, 1].to(torch.int64) - ranges[:, 0].to(torch.int64)).max().item())


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for s, e in sorted(r for r in ranges if r[1] > r[0]):
        if out and s <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _min_window_tokens(grid: Sequence[int], block_sizes: Sequence[int], radius: Sequence[int]) -> int:
    """Tokens of the smallest block window of a (t, h, w) grid: per axis the shorter of the first and the last
    block's span (training ``_min_sample_window_tokens``)."""
    tokens = 1
    for n, b, r in zip(grid, block_sizes, radius):
        first = min(n, (r + 1) * b)
        last = n - max(0, (n - 1) // b - r) * b
        tokens *= min(first, last)
    return tokens


def _ratio_axis_ok(n: int, m: int, r: Fraction) -> bool:
    """Target tokens n vs LR tokens m at ratio r: n - r m in [-1/2, r/2] (the latent rounding of either side)."""
    d = Fraction(int(n)) - r * int(m)
    return Fraction(-1, 2) <= d <= r / 2


def check_paired_grid(tgt_grid: Sequence[int], src_grid: Sequence[int], scale: Sequence) -> None:
    """The source grid must be the target grid downsampled by ``scale``; a mis-tagged fps mode or a mis-sized LR
    would otherwise be clamped silently."""
    for ax, (n, m, s) in enumerate(zip(tgt_grid, src_grid, scale)):
        ok = (int(m) >= 1 and _ratio_axis_ok(n, m, s)) if isinstance(s, Fraction) else -(-int(n) // int(s)) == int(m)
        if not ok:
            raise ValueError(f"lr_cond grid {tuple(src_grid)} is not target grid {tuple(tgt_grid)} / {scale} on axis {ax}")


def _paired_axis_window(
    n_tgt: int, block: int, n_src: int, scale, radius: int, device: torch.device, interp: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per target block along one axis: the [lo, hi] source blocks of the aligned window (the source tokens of the
    block's target tokens, plus the interpolation partner on time, +- radius, clipped)."""
    nb_s = math.ceil(n_src / block)
    i = torch.arange(math.ceil(n_tgt / block), device=device, dtype=torch.int64)
    x0 = i * block
    x1 = torch.clamp((i + 1) * block, max=n_tgt) - 1
    if isinstance(scale, Fraction):
        p, q = scale.numerator, scale.denominator
        lo = torch.clamp((x0 * q) // p, max=n_src - 1) // block
        hi = torch.clamp(-((-(x1 + 1) * q) // p) - 1, min=0, max=n_src - 1) // block
    else:
        lo = torch.clamp(x0 // scale, max=n_src - 1) // block
        hi = torch.clamp((x1 + scale - 1) // scale if interp else x1 // scale, max=n_src - 1) // block
    return (lo - radius).clamp(min=0), (hi + radius).clamp(max=nb_s - 1)


def build_paired_window_runs(
    tgt_grid: tuple[int, int, int],
    block_sizes: tuple[int, int, int],
    src: _VideoStream,
    scale: Sequence,
    radius: tuple[int, int, int],
) -> torch.Tensor:
    """Per target window block, the aligned source-stream blocks as token runs ``[NB_target, NR, 2]`` int32."""
    dev = src.block_ranges.device
    (t_lo, t_hi), (h_lo, h_hi), (w_lo, w_hi) = (
        _paired_axis_window(int(n), int(b), int(m), s, int(r), dev, interp=ax == 0)
        for ax, (n, b, m, s, r) in enumerate(zip(tgt_grid, block_sizes, src.grid, scale, radius))
    )
    nt, nh, nw = (math.ceil(g / b) for g, b in zip(tgt_grid, block_sizes))
    _, snh, snw = src.block_shape
    blk = torch.arange(nt * nh * nw, device=dev, dtype=torch.int64)
    bt, bh, bw = blk // (nh * nw), (blk // nw) % nh, blk % nw
    tl_, th_, hl_, hh_, wl_, wh_ = t_lo[bt], t_hi[bt], h_lo[bh], h_hi[bh], w_lo[bw], w_hi[bw]
    starts, ends = src.block_ranges[:, 0].to(torch.int64), src.block_ranges[:, 1].to(torch.int64)
    runs = []
    for dt in range(int((t_hi - t_lo).max().item()) + 1):
        for dh in range(int((h_hi - h_lo).max().item()) + 1):
            kt, kh = tl_ + dt, hl_ + dh
            ok = (kt <= th_) & (kh <= hh_)
            row = (torch.minimum(kt, th_) * snh + torch.minimum(kh, hh_)) * snw
            runs.append(torch.stack((torch.where(ok, starts[row + wl_], 0), torch.where(ok, ends[row + wh_], 0)), -1))
    return torch.stack(runs, dim=1).to(torch.int32).contiguous()


# ---------------------------------------------------------------------------
# Query tiles
# ---------------------------------------------------------------------------


class TileClusterIndex:
    """The query tiles of the sparse branch (training ``DSAClusterIndex``): tile c holds the tokens
    ``[start_c, end_c)``, dup-padded to the longest tile M; the padding rows are dropped on unpack."""

    def __init__(self, tile_ranges: torch.Tensor) -> None:
        self.ranges = tile_ranges
        starts = tile_ranges[:, 0].to(torch.int64)
        sizes = tile_ranges[:, 1].to(torch.int64) - starts
        self.num_tiles = int(sizes.shape[0])
        self.max_tile_size = int(sizes.max().item()) if self.num_tiles else 0
        row = torch.arange(self.max_tile_size, device=tile_ranges.device).unsqueeze(0)
        # Not clamp: torch_musa's returns its input untouched, in the input's shape, when the input and the bound
        # both have to broadcast - here [1, M] against [C, 1]. The add that follows broadcasts the shape back to
        # [C, M], so nothing raises, and the padding rows of the last tiles index past the sequence.
        self.token_idx = (starts.unsqueeze(1) + torch.minimum(row, (sizes - 1).unsqueeze(1))).reshape(-1)
        self.valid = row < sizes.unsqueeze(1)
        self.valid_rows = self.valid.reshape(-1).nonzero().squeeze(1)
        # Sequence position of every valid tile row, in tile-row order.
        self.row_token = self.token_idx.index_select(0, self.valid_rows)
        # valid_rows[first_valid[c]:first_valid[c + 1]] are tile c's.
        self.first_valid = [0, *sizes.cumsum(0).tolist()]

    def gather_queries(self, q: torch.Tensor, tiles: slice = slice(None)) -> torch.Tensor:
        """[S, H, D] -> [C, M, H, D] of ``tiles``."""
        idx = self.token_idx.view(self.num_tiles, self.max_tile_size)[tiles]
        return q.index_select(0, idx.reshape(-1)).view(*idx.shape, *q.shape[1:])

    def pack_queries(self, q_tiles: torch.Tensor, num_groups: int) -> tuple[torch.Tensor, int]:
        """Packed IndexSparse queries ``[C * G, q_tile_padded, D]``: a tile's rows and its group's query heads are
        the kernel's GQA heads."""
        C, M, H, D = q_tiles.shape
        G = num_groups
        hpg = H // G
        q_tile = M * hpg
        if q_tile > _FFA_TILE:
            raise ValueError(f"window_dsa q tile {M} x {hpg} heads per group exceeds {_FFA_TILE}")
        q_flat = q_tiles.view(C, M, G, hpg, D).permute(0, 2, 1, 3, 4).reshape(C * G, q_tile, D)
        q_tile_padded = 64 if q_tile <= 64 else _FFA_TILE
        if q_tile_padded > q_tile:
            q_flat = nn.functional.pad(q_flat, (0, 0, 0, q_tile_padded - q_tile))
        return q_flat.contiguous(), q_tile

    def unpack(
        self, out: torch.Tensor, lse: torch.Tensor, tiles: slice, *, num_heads: int, num_groups: int, q_tile: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Packed ``[C * G, q_tile_padded, D]`` output / ``[C * G, q_tile_padded]`` lse of ``tiles`` -> their valid
        rows: sequence positions [n], output [n, H, D] and lse [n, H]."""
        M, G, H = self.max_tile_size, num_groups, num_heads
        C, hpg, D = out.shape[0] // G, H // G, out.shape[-1]
        out = out[:, :q_tile].reshape(C, G, M, hpg, D).permute(0, 2, 1, 3, 4).reshape(C * M, H, D)
        lse = lse[:, :q_tile].reshape(C, G, M, hpg).permute(0, 2, 1, 3).reshape(C * M, H)
        token, rows = self.rows_of(tiles)
        return token, out.index_select(0, rows), lse.index_select(0, rows)

    def rows_of(self, tiles: slice) -> tuple[torch.Tensor, torch.Tensor]:
        """The valid rows of ``tiles``: their sequence positions [n] and their rows ``c * M + m`` of the tiles."""
        valid = slice(self.first_valid[tiles.start], self.first_valid[tiles.stop])
        return self.row_token[valid], self.valid_rows[valid] - tiles.start * self.max_tile_size


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WindowDSAPool:
    """One top-k pool: the video keys ``[start, end)``; every tile selects ``k`` of them outside its window.
    ``window_runs`` [C, NR, 2] int32 are the tiles' window runs inside the pool, relative to ``start``."""

    name: str
    start: int
    end: int
    k: int
    window_runs: torch.Tensor
    # Longest single run of window_runs, and widest tile's window from its first key to its last, so masking and
    # sizing the selection's window bitmap need no host sync.
    longest_run: int
    window_span: int


@dataclass(frozen=True)
class WindowDSAKey:
    """Per-request attention plan of a window_dsa model, in dispatched (block-order) sequence coordinates."""

    q_ranges: torch.Tensor
    k_ranges: torch.Tensor
    attn_type_map: torch.Tensor
    max_seqlen_q: int
    # Video tokens of every stream, [0, all_video_token_num); the sparse branch covers exactly these rows.
    all_video_token_num: int
    tiles: TileClusterIndex
    # Pools that select (k > 0), in list order; empty when every pool is attended densely.
    pools: tuple[WindowDSAPool, ...]


@dataclass(frozen=True)
class WindowDSALayout:
    # Sample position of the token at every dispatched position: dispatched = sample[token_order].
    token_order: torch.Tensor
    key: WindowDSAKey


def _normalize_ref_streams(ref_streams, video_token_num: int, valid_token_num: int) -> list[tuple]:
    streams = []
    for s, e, grid in ref_streams:
        s, e, grid = int(s), int(e), tuple(int(x) for x in grid)
        if e <= s:
            continue
        if len(grid) != 3 or math.prod(grid) != e - s or min(grid) < 1:
            raise ValueError(f"reference chunk [{s}, {e}) has grid {grid} (needs t*h*w = {e - s})")
        streams.append((s, e, grid))
    streams.sort()
    prev = video_token_num
    for s, e, _ in streams:
        if s < prev or e > valid_token_num:
            raise ValueError(f"reference chunks must be disjoint and inside [{video_token_num}, {valid_token_num})")
        prev = e
    return streams


class _LayoutBuilder:
    """The plan of training ``HybridWindowDSAHandler`` (sparse stage, no ``cond_no_target``) without its CP
    dispatch: this implementation splits the dispatched sequence with the Ulysses scheduler."""

    def __init__(
        self,
        config: WindowDSAConfig,
        *,
        patch_nums: tuple[int, int, int],
        total_token_num: int,
        valid_token_num: int,
        ref_streams: Sequence[tuple],
        lr_streams: Sequence[PairedStream],
        image_ref_streams: Sequence[tuple[int, int]],
        device: torch.device,
    ) -> None:
        self.cfg = config
        self.device = device
        self.patch_nums = tuple(int(x) for x in patch_nums)
        self.total, self.valid = int(total_token_num), int(valid_token_num)
        self.V = math.prod(self.patch_nums)
        if not 0 < self.V <= self.valid <= self.total:
            raise ValueError(f"window_dsa layout: V={self.V} valid={self.valid} total={self.total}")
        refs = _normalize_ref_streams(ref_streams, self.V, self.valid)
        ref_grids = {(s, e): g for s, e, g in refs}
        for p in lr_streams:
            if ref_grids.get((p.start, p.end)) != tuple(p.grid):
                raise ValueError(f"lr_cond stream [{p.start}, {p.end}) is not one of the reference streams")
            check_paired_grid(self.patch_nums, p.grid, p.scale)
        self.lr_streams = sorted(lr_streams, key=lambda p: p.start)
        dense_keys: frozenset = frozenset()
        if config.ref_image_dense:
            images = {(int(s), int(e)) for s, e in image_ref_streams if e > s}
            if any(ref_grids.get(key, (0,))[0] != 1 for key in images):
                raise ValueError("an image reference is not a 1-frame reference stream")
            lr_keys = {(p.start, p.end) for p in self.lr_streams}
            if images & lr_keys:
                raise ValueError("an lr_cond stream is tagged as a reference image")
            dense_keys = frozenset(images | (lr_keys if config.ref_lr in (None, "dense") else set()))
            refs.sort(key=lambda x: ((x[0], x[1]) not in dense_keys, x[0]))
        self.refs, self.dense_keys = refs, dense_keys
        self.R = sum(e - s for s, e, _ in refs)
        self.Vall = self.V + self.R
        self.dense_ref_token_num = sum(e - s for s, e in dense_keys)
        self.token_order, self.streams = self._token_order()
        self._prepare_layout()

    def build(self) -> WindowDSALayout:
        window_q, window_k, window_max_q = self._window_ranges()
        dense_q, dense_k = self._dense_ranges()
        q_ranges = _cat_ranges([dense_q, window_q], self.device)
        k_ranges = _cat_ranges([dense_k, window_k], self.device)
        key = WindowDSAKey(
            q_ranges=q_ranges,
            k_ranges=k_ranges,
            attn_type_map=torch.zeros(q_ranges.shape[0], device=self.device, dtype=torch.int32),
            max_seqlen_q=max(window_max_q, _max_range_len(q_ranges)),
            all_video_token_num=self.Vall,
            tiles=TileClusterIndex(self.tiles),
            pools=tuple(self._selected_pool(p) for p in self.pools if p["k"] > 0),
        )
        return WindowDSALayout(token_order=self.token_order, key=key)

    def _selected_pool(self, pool: dict) -> WindowDSAPool:
        runs = self._pool_runs(pool["start"], pool["end"])
        return WindowDSAPool(pool["name"], pool["start"], pool["end"], pool["k"], runs, *window_extent(runs))

    def _stream(self, offset: int, grid: tuple, *, is_target: bool, dense: bool) -> _VideoStream:
        bs = self.cfg.block_sizes
        return _VideoStream(
            offset=offset,
            num_tokens=math.prod(grid),
            grid=grid,
            block_shape=tuple(math.ceil(g / b) for g, b in zip(grid, bs)),
            block_ranges=_block_ranges(grid, bs, self.device) + offset,
            is_target=is_target,
            dense=dense,
        )

    def _token_order(self) -> tuple[torch.Tensor, list[_VideoStream]]:
        dev, bs = self.device, self.cfg.block_sizes
        parts = [_block_order(torch.arange(self.V, device=dev), self.patch_nums, bs)]
        streams = [self._stream(0, self.patch_nums, is_target=True, dense=False)]
        is_ref = torch.zeros(self.valid, dtype=torch.bool, device=dev)
        offset = self.V
        for s, e, grid in self.refs:
            parts.append(_block_order(torch.arange(s, e, device=dev), grid, bs))
            streams.append(self._stream(offset, grid, is_target=False, dense=(s, e) in self.dense_keys))
            is_ref[s:e] = True
            offset += e - s
        tail = torch.arange(self.V, self.valid, device=dev)
        parts += [tail[~is_ref[self.V :]], torch.arange(self.valid, self.total, device=dev)]
        return torch.cat(parts).contiguous(), streams

    def _stream_tiles(self, st: _VideoStream) -> tuple[torch.Tensor, torch.Tensor]:
        """Tiles of one stream: every window block cut along t into q_tile_t frames (a tile is contiguous since a
        block is (t, h, w) ordered). Returns (tile token ranges [C, 2] int32, parent block [C] int64)."""
        nt, nh, nw = st.block_shape
        bt, bh, bw = self.cfg.block_sizes
        T, Hh, Ww = st.grid
        t_sz = _dim_block_sizes(T, bt, self.device)
        hw = (_dim_block_sizes(Hh, bh, self.device)[:, None] * _dim_block_sizes(Ww, bw, self.device)[None, :]).flatten()
        blk = torch.arange(nt * nh * nw, device=self.device, dtype=torch.int64)
        blk_t, blk_hw = t_sz[blk // (nh * nw)], hw[blk % (nh * nw)]
        q_tile_t = self.cfg.q_tile_t
        n_tiles = (blk_t + q_tile_t - 1) // q_tile_t
        parent = torch.repeat_interleave(blk, n_tiles)
        j = torch.arange(parent.numel(), device=self.device) - (torch.cumsum(n_tiles, 0) - n_tiles)[parent]
        start = st.block_ranges[:, 0].to(torch.int64)[parent] + j * q_tile_t * blk_hw[parent]
        end = torch.minimum(start + q_tile_t * blk_hw[parent], st.block_ranges[:, 1].to(torch.int64)[parent])
        return torch.stack((start, end), 1).to(torch.int32).contiguous(), parent

    def _lr_stream_of(self, p: PairedStream) -> _VideoStream:
        index = {(s, e): i + 1 for i, (s, e, _) in enumerate(self.refs)}
        return self.streams[index[(p.start, p.end)]]

    def _lr_key_ranges(self) -> list[tuple[int, int]]:
        return [(st.offset, st.offset + st.num_tokens) for st in map(self._lr_stream_of, self.lr_streams)]

    def _lr_block_runs(self) -> torch.Tensor:
        """Extra window runs of every target block: the aligned LR blocks ("window") or the whole LR stream."""
        nb = self.streams[0].block_ranges.shape[0]
        parts = []
        for p in self.lr_streams:
            st = self._lr_stream_of(p)
            if self.cfg.lr_attn == "window":
                runs = build_paired_window_runs(
                    self.patch_nums, self.cfg.block_sizes, st, p.scale, tuple(self.cfg.lr_window_radius)
                )
                parts.append(runs)
            else:
                whole = torch.tensor([[[st.offset, st.offset + st.num_tokens]]], dtype=torch.int32, device=self.device)
                parts.append(whole.expand(nb, 1, 2))
        return torch.cat(parts, dim=1).contiguous()

    def _prepare_layout(self) -> None:
        tiles, runs, is_target = [], [], []
        self.lr_runs = None
        for st in self.streams:
            t, parent = self._stream_tiles(st)
            r = build_block_window_runs(st.block_ranges, st.block_shape, self.cfg.block_radius)
            if st.is_target and self.lr_streams and self.cfg.lr_attn != "pool":
                # The LR window joins the target tiles' window runs, so it is masked out of their top-k too.
                self.lr_runs = self._lr_block_runs()
                r = torch.cat((r, self.lr_runs), dim=1)
            elif self.lr_runs is not None:
                r = torch.cat((r, r.new_zeros(r.shape[0], self.lr_runs.shape[1], 2)), dim=1)
            tiles.append(t)
            runs.append(r[parent])
            is_target.append(torch.full((t.shape[0],), st.is_target, dtype=torch.bool, device=self.device))
        self.tiles = torch.cat(tiles).contiguous()
        self.tile_runs = torch.cat(runs).contiguous()
        self.pools = self._pools(int(torch.cat(is_target).sum().item()))
        self._dense_plan()

    def _pools(self, num_target_tiles: int) -> list[dict]:
        cfg, V, Vall = self.cfg, self.V, self.Vall
        if cfg.pool == "shared":
            specs = [("all", 0, Vall, cfg.k)]
        elif cfg.ref_image_dense:
            # The dense reference streams [V, Vd) are in no pool; the video references [Vd, Vall) are the "ref" pool.
            Vd = V + self.dense_ref_token_num
            specs = [("video", 0, V, cfg.k_video)] + ([("ref", Vd, Vall, cfg.k_ref_video)] if Vall > Vd else [])
        else:
            specs = [("video", 0, V, cfg.k_video)] + (
                [("ref", V, Vall, self.R if cfg.k_ref < 0 else cfg.k_ref)] if self.R else []
            )
        pools = []
        for name, p0, p1, k in specs:
            avail = (p1 - p0) - self._pool_max_window(p0, p1)
            dense = k >= avail or (name == "ref" and cfg.k_ref < 0 and not cfg.ref_image_dense)
            dense = dense or (name == "video" and self._small_video())
            pools.append(dict(name=name, start=p0, end=p1, k=0 if dense else k, dense=dense))
        return pools

    def _small_video(self) -> bool:
        """dense_small_video: the target video is at most max(k_video + its smallest window, the minimum
        sparse size) tokens."""
        cfg = self.cfg
        if not cfg.dense_small_video:
            return False
        floor = cfg.k_video + _min_window_tokens(self.patch_nums, cfg.block_sizes, cfg.block_radius)
        minimum = 4 * cfg.k_video if cfg.min_sparse_video_tokens is None else cfg.min_sparse_video_tokens
        return self.V <= max(floor, minimum)

    def _dense_plan(self) -> None:
        V, Vall = self.V, self.Vall
        dense_ranges = [(p["start"], p["end"]) for p in self.pools if p["dense"]]
        if self.dense_ref_token_num:
            dense_ranges.append((V, V + self.dense_ref_token_num))
        target_pool_dense = any(p["dense"] and p["start"] < V for p in self.pools)
        ref_pool_dense = any(p["dense"] and p["end"] > V for p in self.pools) if self.R else True
        self.target_dense_k = _merge_ranges(dense_ranges + [(Vall, self.valid)])
        self.ref_dense_k = self.target_dense_k
        self.target_window, self.ref_window = not target_pool_dense, not ref_pool_dense
        self.lr_window = None
        if self.lr_streams and self.cfg.lr_attn == "dense":
            self.target_dense_k = _merge_ranges(self.target_dense_k + self._lr_key_ranges())
        elif self.lr_runs is not None:
            lr_keys = self._lr_key_ranges()
            covered = [any(d0 <= s and e <= d1 for d0, d1 in self.target_dense_k) for s, e in lr_keys]
            touched = [any(d0 < e and s < d1 for d0, d1 in self.target_dense_k) for s, e in lr_keys]
            if any(touched) and not all(covered):
                raise NotImplementedError("window_dsa: lr_cond streams partly dense for target rows")
            if not any(touched):
                q = self.streams[0].block_ranges[:, None, :].expand_as(self.lr_runs)
                keep = self.lr_runs[..., 1] > self.lr_runs[..., 0]
                self.lr_window = (q[keep].contiguous(), self.lr_runs[keep].contiguous())

    def _pool_runs(self, p0: int, p1: int) -> torch.Tensor:
        """Window runs of every tile inside the pool [p0, p1), relative to p0 ((0, 0) = empty or elsewhere)."""
        runs = self.tile_runs
        keep = ((runs[..., 0] >= p0) & (runs[..., 1] <= p1) & (runs[..., 1] > runs[..., 0]))[..., None]
        return torch.where(keep, runs - p0, torch.zeros_like(runs)).to(torch.int32).contiguous()

    def _pool_max_window(self, p0: int, p1: int) -> int:
        runs = self._pool_runs(p0, p1)
        return int((runs[..., 1].to(torch.int64) - runs[..., 0].to(torch.int64)).sum(-1).max().item())

    def _window_ranges(self) -> tuple[torch.Tensor, torch.Tensor, int]:
        q_parts, k_parts = [], []
        if not self.target_window and self.lr_window is not None:
            q_parts.append(self.lr_window[0])
            k_parts.append(self.lr_window[1])
        for st in self.streams:
            if st.dense or not (self.target_window if st.is_target else self.ref_window):
                continue
            q, k = _block_grid_ranges(st.block_ranges, st.block_shape, self.cfg.block_radius)
            q_parts.append(q)
            k_parts.append(k)
            if st.is_target and self.lr_window is not None:
                q_parts.append(self.lr_window[0])
                k_parts.append(self.lr_window[1])
        q_ranges = _cat_ranges(q_parts, self.device)
        return q_ranges, _cat_ranges(k_parts, self.device), _max_range_len(q_ranges)

    def _dense_ranges(self) -> tuple[torch.Tensor, torch.Tensor]:
        pairs = [("target", kr) for kr in self.target_dense_k]
        if self.refs:
            pairs += [("ref", kr) for kr in self.ref_dense_k]
        if self.Vall < self.valid:
            pairs.append(("tail", (0, self.valid)))
        if self.valid < self.total:
            pairs.append(("pad", (self.valid, self.total)))
        q_parts, k_parts = [], []
        for cls, k_range in pairs:
            if cls == "target":
                q = self.streams[0].block_ranges
            elif cls == "ref":
                q = torch.cat([st.block_ranges for st in self.streams[1:]])
            else:
                q_range = (self.Vall, self.valid) if cls == "tail" else (self.valid, self.total)
                q = _chunked_q_ranges(q_range, math.prod(self.cfg.block_sizes), self.device)
            if q.numel():
                q_parts.append(q.to(torch.int32))
                k_parts.append(torch.tensor(k_range, device=self.device, dtype=torch.int32).view(1, 2).expand(q.shape[0], 2))
        return _cat_ranges(q_parts, self.device), _cat_ranges(k_parts, self.device)


def _chunked_q_ranges(q_range: tuple[int, int], step: int, device: torch.device) -> torch.Tensor:
    """A dense row range cut into q ranges of ``step`` rows, so it does not raise FFA's max_seqlen_q."""
    starts = torch.arange(q_range[0], q_range[1], step, device=device, dtype=torch.int32)
    return torch.stack((starts, torch.clamp(starts + step, max=q_range[1])), dim=1)


def _dense_key(total_token_num: int, valid_token_num: int, step: int, device: torch.device) -> WindowDSAKey:
    """The plan of a sample without video: every row attends every valid row, the padding only itself."""
    q_parts = [_chunked_q_ranges((0, valid_token_num), step, device)]
    k_parts = [torch.tensor([[0, valid_token_num]], device=device, dtype=torch.int32).expand(q_parts[0].shape[0], 2)]
    if valid_token_num < total_token_num:
        q_parts.append(_chunked_q_ranges((valid_token_num, total_token_num), step, device))
        pad = torch.tensor([[valid_token_num, total_token_num]], device=device, dtype=torch.int32)
        k_parts.append(pad.expand(q_parts[1].shape[0], 2))
    q_ranges = _cat_ranges(q_parts, device)
    return WindowDSAKey(
        q_ranges=q_ranges,
        k_ranges=_cat_ranges(k_parts, device),
        attn_type_map=torch.zeros(q_ranges.shape[0], device=device, dtype=torch.int32),
        max_seqlen_q=_max_range_len(q_ranges),
        all_video_token_num=0,
        tiles=TileClusterIndex(torch.empty((0, 2), device=device, dtype=torch.int32)),
        pools=(),
    )


def build_window_dsa_layout(
    config: WindowDSAConfig,
    *,
    patch_nums: tuple[int, int, int],
    total_token_num: int,
    valid_token_num: int,
    ref_streams: Sequence[tuple],
    lr_streams: Sequence[PairedStream],
    image_ref_streams: Sequence[tuple[int, int]],
    device: torch.device,
) -> WindowDSALayout:
    """Dispatch order and attention plan of one sample.

    ``ref_streams`` are (start, end, (t, h, w)) reference visual chunks in sample coordinates, ``lr_streams`` the
    SR LR stream(s) among them, ``image_ref_streams`` the (start, end) reference images among them.
    """
    return _LayoutBuilder(
        config,
        patch_nums=patch_nums,
        total_token_num=total_token_num,
        valid_token_num=valid_token_num,
        ref_streams=ref_streams,
        lr_streams=lr_streams,
        image_ref_streams=image_ref_streams,
        device=device,
    ).build()


# Ported from the online gaga4 window_dsa: the query-row split of attention across nodes (CP > heads' Ulysses).
def split_rows(key: WindowDSAKey, rows: int, parts: int) -> list[int]:
    """Bounds ``[0, b_1, ..., rows]`` of *parts* query row ranges near an even split of the *rows* dispatched rows.

    Each inner bound is a tile start, or past the tiles: a tile selects its keys by the mean of all its queries, so
    one cut through a tile would change what both halves attend."""
    ranges = key.tiles.ranges
    if ranges.numel() == 0:
        # A dense plan (the base's first steps, a small video) has no tiles to respect: split evenly.
        return [i * rows // parts for i in range(parts)] + [rows]
    cuts = torch.cat((ranges[:, 0], ranges[-1:, 1])).tolist()
    bounds = [0]
    for i in range(1, parts):
        target = i * rows // parts
        if target >= cuts[-1]:
            bound = target
        else:
            j = bisect.bisect_left(cuts, target)
            bound = cuts[j] if j == 0 or cuts[j] - target <= target - cuts[j - 1] else cuts[j - 1]
        bounds.append(max(bound, bounds[-1]))
    return bounds + [rows]


def _row_cost_prefixes(key: WindowDSAKey, rows: int) -> tuple["np.ndarray", "np.ndarray"]:
    """Prefix sums ``[rows + 1]`` of each query row's attended keys, (dense, sparse): the lengths of its dense key
    ranges (every range attends fully), and for a sparse tile row its window runs plus the ``k`` it selects from
    every pool. Built on the host from the plan's small range tensors."""
    import numpy as np

    def prefix(diff):
        return np.concatenate(([0.0], np.cumsum(np.cumsum(diff[:rows]))))

    diff = np.zeros(rows + 1, dtype=np.float64)
    if key.q_ranges.numel():
        q = key.q_ranges.to(torch.int64).cpu().numpy().clip(0, rows)
        k = key.k_ranges.to(torch.int64).cpu().numpy()
        length = (k[:, 1] - k[:, 0]).clip(min=0).astype(np.float64)
        np.add.at(diff, q[:, 0], length)
        np.add.at(diff, q[:, 1], -length)
    dense = prefix(diff)
    diff = np.zeros(rows + 1, dtype=np.float64)
    if key.pools and key.tiles.ranges.numel():
        # A tile row attends its window runs and the k keys it selects outside them, in every pool.
        t = key.tiles.ranges.to(torch.int64).cpu().numpy().clip(0, rows)
        per_tile = np.full(t.shape[0], float(sum(min(p.k, p.end - p.start) for p in key.pools)))
        for p in key.pools:
            runs = p.window_runs.to(torch.int64)
            per_tile += (runs[..., 1] - runs[..., 0]).clamp(min=0).sum(-1).cpu().numpy()[: t.shape[0]]
        np.add.at(diff, t[:, 0], per_tile)
        np.add.at(diff, t[:, 1], -per_tile)
    return dense, prefix(diff)


# MAGI2_ROWS_DENSE_WEIGHT: time of a dense attended key relative to a sparse one (the sparse branch gathers its keys
# and runs less efficient kernels), for split_rows_by_cost.
_DENSE_WEIGHT = float(os.environ.get("MAGI2_ROWS_DENSE_WEIGHT", "1.0"))


def _row_cost_prefix(key: WindowDSAKey, rows: int) -> "np.ndarray":
    dense, sparse = _row_cost_prefixes(key, rows)
    return sparse + _DENSE_WEIGHT * dense


def rows_cost_report(key: WindowDSAKey, rows: int, bounds: Sequence[int]) -> str:
    """Attended keys (millions, dense / sparse) of each part of *bounds*, for the split log."""
    dense, sparse = _row_cost_prefixes(key, rows)
    return " ".join(
        f"[{(dense[b] - dense[a]) / 1e6:.0f}M dense {(sparse[b] - sparse[a]) / 1e6:.0f}M sparse]" for a, b in zip(bounds, bounds[1:])
    )


def split_rows_by_cost(key: WindowDSAKey, rows: int, parts: int) -> list[int]:
    """:func:`split_rows` with the bounds placed at equal attention work (:func:`_row_cost_prefix`) rather than equal
    row counts; inner bounds stay tile starts or past the tiles, so every row's output is the same either way."""
    import numpy as np

    prefix = _row_cost_prefix(key, rows)
    ranges = key.tiles.ranges
    cuts = torch.cat((ranges[:, 0], ranges[-1:, 1])).tolist() if ranges.numel() else []
    bounds = [0]
    for i in range(1, parts):
        goal = prefix[-1] * i / parts
        target = int(np.searchsorted(prefix, goal))
        if not cuts or target >= cuts[-1]:
            bound = min(target, rows)
        else:
            j = bisect.bisect_left(cuts, target)
            options = [cuts[j]] if j == 0 else [cuts[j - 1], cuts[j]]
            bound = min(options, key=lambda c: abs(prefix[c] - goal))
        bounds.append(max(bound, bounds[-1]))
    return bounds + [rows]


def rows_key(key: WindowDSAKey, q0: int, q1: int) -> WindowDSAKey:
    """The plan of query rows ``[q0, q1)`` only (bounds from :func:`split_rows`), in their own coordinates: q row 0 is
    sequence row q0, the keys stay the whole sequence's. Every range attends fully (``attn_type_map`` 0), so a range
    cut to its rows inside ``[q0, q1)`` scores those rows as the whole range does."""
    q, k = key.q_ranges, key.k_ranges
    lo, hi = q[:, 0].clamp(min=q0), q[:, 1].clamp(max=q1)
    keep = (hi > lo).nonzero().squeeze(1)
    q_ranges = (torch.stack((lo, hi), 1).index_select(0, keep) - q0).to(q.dtype).contiguous()
    starts = key.tiles.ranges[:, 0].tolist()
    t0, t1 = bisect.bisect_left(starts, q0), bisect.bisect_left(starts, q1)
    tiles, pools = key.tiles, ()
    if t1 > t0:
        tiles = TileClusterIndex((key.tiles.ranges[t0:t1] - q0).contiguous())
        pools = tuple(replace(p, window_runs=p.window_runs[t0:t1].contiguous()) for p in key.pools)
    return replace(
        key,
        q_ranges=q_ranges,
        k_ranges=k.index_select(0, keep).contiguous(),
        attn_type_map=key.attn_type_map.index_select(0, keep).contiguous(),
        tiles=tiles,
        pools=pools,
    )


@dataclass(frozen=True)
class PackedWindowDSAKey:
    """The plans of a varlen pack: sample i is the dispatched rows ``[starts[i], starts[i + 1])`` (the last one up
    to the end of the sequence) and attends only them, by ``keys[i]`` in its own row coordinates."""

    starts: tuple[int, ...]
    keys: tuple[WindowDSAKey, ...]

    @classmethod
    def single(cls, key: WindowDSAKey) -> PackedWindowDSAKey:
        return cls(starts=(0,), keys=(key,))


@dataclass(frozen=True)
class PackedWindowDSALayout:
    # Pack position of the token at every dispatched position: dispatched = pack[token_order].
    token_order: torch.Tensor
    key: PackedWindowDSAKey


def build_packed_window_dsa_layout(
    config: WindowDSAConfig,
    *,
    samples: Sequence[tuple[tuple[int, int, int], int]],
    total_token_num: int,
    device: torch.device,
    dense: bool = False,
) -> PackedWindowDSALayout:
    """Dispatch order and plans of a varlen pack of ``samples``, each ((t, h, w) video token grid, token count) and
    laid out [video][tail] as the MAGI-2 base packs its CFG branches. A sample's references stay in its dense tail
    (the base window_dsa); the padding up to ``total_token_num`` goes with the last sample. ``dense``:
    every sample attends itself whole in pack order (a sparse base's dense steps), as a sample without video does."""
    starts = [sum(n for _, n in samples[:i]) for i in range(len(samples))]
    if starts[-1] + samples[-1][1] > total_token_num:
        raise ValueError(f"window_dsa pack of {starts[-1] + samples[-1][1]} tokens exceeds {total_token_num}")
    ends = [*starts[1:], total_token_num]
    orders, keys = [], []
    for (patch_nums, token_num), start, end in zip(samples, starts, ends):
        if dense or math.prod(patch_nums) == 0:
            order = torch.arange(end - start, device=device)
            key = _dense_key(end - start, token_num, math.prod(config.block_sizes), device)
        else:
            layout = build_window_dsa_layout(
                config,
                patch_nums=patch_nums,
                total_token_num=end - start,
                valid_token_num=token_num,
                ref_streams=(),
                lr_streams=(),
                image_ref_streams=(),
                device=device,
            )
            order, key = layout.token_order, layout.key
        orders.append(order + start)
        keys.append(key)
    return PackedWindowDSALayout(torch.cat(orders).contiguous(), PackedWindowDSAKey(tuple(starts), tuple(keys)))


# ---------------------------------------------------------------------------
# Tile indexer
# ---------------------------------------------------------------------------


class IndexerProjections(NamedTuple):
    """A :class:`TileIndexer`'s weights, as the window_dsa op takes them: graph weight offload loads only graph inputs."""

    q: torch.Tensor
    q2: torch.Tensor
    k: torch.Tensor
    k2: torch.Tensor


class TileIndexer(nn.Module):
    """Learned key scorer of one window_dsa layer (training ``TileIndexer``).

    Per head, phi(x) = relu(P2 relu(P1 x)) of the post-RoPE q and k; a tile is the mean phi_q of its valid queries,
    the score of key j for tile c and KV group g sums <A_c, phi_k(k_j)> over the group's query heads. The stored
    projections are the effective ones divided by ``lr_mult_saved``.
    """

    def __init__(self, num_heads: int, head_dim: int, config: TileIndexerConfig) -> None:
        super().__init__()
        if config.hidden > head_dim:
            raise ValueError(f"tile indexer hidden={config.hidden} exceeds head_dim={head_dim}")
        self.num_heads, self.head_dim, self.rank = num_heads, head_dim, config.rank
        self.proj_q = nn.Parameter(torch.empty(num_heads, head_dim, config.hidden, dtype=torch.float32))
        self.proj_k = nn.Parameter(torch.empty(num_heads, head_dim, config.hidden, dtype=torch.float32))
        self.proj_q2 = nn.Parameter(torch.empty(num_heads, config.hidden, config.rank, dtype=torch.float32))
        self.proj_k2 = nn.Parameter(torch.empty(num_heads, config.hidden, config.rank, dtype=torch.float32))
        # One element, float64: the checkpoint layout of the training storage multiplier.
        self.register_buffer("lr_mult_saved", torch.tensor([config.lr_mult], dtype=torch.float64))

    def projections(self) -> IndexerProjections:
        return IndexerProjections(self.proj_q, self.proj_q2, self.proj_k, self.proj_k2)

    def _scaled(self, weights: tuple[torch.Tensor, ...], heads: slice, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
        # The multiplier stays a tensor: reading it on the host would sync every layer.
        mult = self.lr_mult_saved.to(torch.float32)
        return tuple((w[heads] * mult).to(dtype) for w in weights)

    def tile_features(
        self,
        q_tiles: torch.Tensor,
        valid: torch.Tensor,
        heads_per_group: int,
        head_offset: int,
        projections: Optional[IndexerProjections] = None,
    ) -> torch.Tensor:
        """q_tiles [C, M, H, D] (bf16), valid [C, M] -> A [C, G, F] fp32, F = heads_per_group * rank: A . kf
        (:meth:`key_features`) sums the group's per-head scores. ``projections`` (default :meth:`projections`) are
        the weights read."""
        C, M, H, D = q_tiles.shape
        p = self.projections() if projections is None else projections
        w1q, w2q = self._scaled((p.q, p.q2), slice(head_offset, head_offset + H), q_tiles.dtype)
        # The relu of the projection is the one ``tile_relu_mean`` would take of its scaled rows.
        qf = project_relu(q_tiles.reshape(C * M, H, D), w1q, w2q, out_dtype=q_tiles.dtype)
        return tile_relu_mean(qf, valid, self.head_dim**-0.5).reshape(C, H // heads_per_group, -1)

    def key_features(
        self,
        keys: list[torch.Tensor],
        heads_per_group: int,
        head_offset: int,
        projections: Optional[IndexerProjections] = None,
        *,
        chunk_rows: Optional[int] = None,
    ) -> list[torch.Tensor]:
        """keys [[S_i, H, D]] (bf16) -> kf [S_i, G, F] fp32 per key set; ``projections`` as in :meth:`tile_features`.
        ``chunk_rows`` bounds the rows the reference projection takes at once (see :func:`project_relu`)."""
        p = self.projections() if projections is None else projections
        features = []
        for k in keys:
            length, H, _ = k.shape
            w1k, w2k = self._scaled((p.k, p.k2), slice(head_offset, head_offset + H), k.dtype)
            kf = project_relu(k, w1k, w2k, out_dtype=torch.float32, chunk_rows=chunk_rows)
            features.append(kf.reshape(length, H // heads_per_group, self.rank * heads_per_group))
        return features


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


@contextlib.contextmanager
def _tf32_matmul(device_type: str):
    """TF32 fp32 GEMMs on ``device_type`` inside the block: the scores the indexer was trained and selected with."""
    if device_type == "cpu":  # no TF32 there
        yield
        return
    # Each backend's GEMMs read their own switch: torch_musa's ``torch.backends.musa``, never ``torch.backends.cuda``.
    matmul = getattr(torch.backends, device_type).matmul
    # torch >= 2.9 deprecates allow_tf32 for fp32_precision and rejects mixing the two.
    name, value = ("fp32_precision", "tf32") if hasattr(matmul, "fp32_precision") else ("allow_tf32", True)
    prev = getattr(matmul, name)
    setattr(matmul, name, value)
    try:
        yield
    finally:
        setattr(matmul, name, prev)


def _select(
    pool: WindowDSAPool,
    A: torch.Tensor,
    kf: torch.Tensor,
    first_tile: int,
    out: torch.Tensor,
    *,
    score_chunk_bytes: int,
    by_threshold: bool = False,
    every_pool_by_threshold: bool = False,
) -> None:
    """Top-k pool keys of every (tile, group) outside the tile's window into ``out`` [C, G, k] as int32 rows of the
    keys [S, G] viewed [S * G] (see ``topk_select``); A holds the tiles from ``first_tile`` on.

    The scores go a group at a time: a selection row is one (tile, group) either way, and the GEMM of three times
    the tiles of one group writes its 2 GiB faster than that of every group (H200 35%, S5000 19%), with the same
    TF32 products. A group's lists come out as rows of its own keys [S] and take the keys [S, G] rows after, all
    groups in one pass (on a group's strided lists S5000's elementwise kernels took 3.7 ms a layer).

    ``by_threshold`` selects a pool whose scores take more than one chunk by threshold (see _THRESHOLD_SAMPLE),
    ``every_pool_by_threshold`` every pool, as a device whose ``threshold_candidates`` writes no scores does; a pool
    of fewer keys than the sample has no sample to take and its scores fit one chunk."""
    C, G, _ = A.shape
    P = kf.shape[0]
    chunk = max(1, score_chunk_bytes // (P * 4))
    kf_groups = kf.permute(1, 0, 2)  # [G, P, F], how the key features lie
    if P >= max(8 * pool.k, _THRESHOLD_SAMPLE) and (every_pool_by_threshold or (by_threshold and chunk < C)):
        _select_by_threshold(pool, A, kf_groups, first_tile, out, chunk, score_chunk_bytes)
    else:
        for c0 in range(0, C, chunk):
            c1 = min(c0 + chunk, C)
            runs = pool.window_runs[first_tile + c0 : first_tile + c1]
            for g in range(G):
                with _tf32_matmul(A.device.type):
                    scores = torch.mm(A[c0:c1, g], kf_groups[g].T).view(c1 - c0, 1, P)
                rows = out[c0:c1, g : g + 1]
                topk_select(scores, pool.k, runs, pool.longest_run, pool.window_span, start=pool.start, out=rows)
                del scores
    groups = torch.arange(G, dtype=out.dtype, device=out.device).view(1, G, 1)
    torch.add(groups, out, alpha=G, out=out)


def _select_rows(
    pool: WindowDSAPool, A: torch.Tensor, kf_groups: torch.Tensor, first_tile: int, out: torch.Tensor, rows: torch.Tensor
) -> None:
    """The selection of the tiles ``rows`` of A, every group, from one score GEMM each."""
    G, P, _ = kf_groups.shape
    runs = pool.window_runs[first_tile + rows]
    for g in range(G):
        with _tf32_matmul(A.device.type):
            scores = torch.mm(A[rows, g], kf_groups[g].T).view(rows.numel(), 1, P)
        picked = torch.empty(rows.numel(), 1, pool.k, dtype=out.dtype, device=out.device)
        topk_select(scores, pool.k, runs, pool.longest_run, pool.window_span, start=pool.start, out=picked)
        del scores
        out[rows, g] = picked[:, 0]


def _select_by_threshold(
    pool: WindowDSAPool,
    A: torch.Tensor,
    kf_groups: torch.Tensor,
    first_tile: int,
    out: torch.Tensor,
    chunk: int,
    score_chunk_bytes: int,
) -> None:
    """The selection by threshold (see _THRESHOLD_SAMPLE); one host sync."""
    C, G, _ = A.shape
    musa = A.device.type == "musa"
    if musa and C > _MUSA_THRESHOLD_ROWS:
        for c0 in range(0, C, _MUSA_THRESHOLD_ROWS):
            c1 = min(c0 + _MUSA_THRESHOLD_ROWS, C)
            _select_by_threshold(pool, A[c0:c1], kf_groups, first_tile + c0, out[c0:c1], chunk, score_chunk_bytes)
        return
    P, k = kf_groups.shape[1], pool.k
    runs = pool.window_runs[first_tile : first_tile + C]
    sample = min(_MUSA_THRESHOLD_SAMPLE, P) if musa else _THRESHOLD_SAMPLE
    sigmas = _MUSA_THRESHOLD_SIGMAS if musa else _THRESHOLD_SIGMAS
    m = k * sample / P
    rank = min(sample, math.ceil(m + sigmas * math.sqrt(m)))
    step = P // sample
    cap = (_MUSA_THRESHOLD_CANDIDATES if musa else _THRESHOLD_CANDIDATES) * k
    cand_s = torch.empty(C, cap, dtype=torch.float32, device=A.device)
    cand_p = torch.empty(C, cap, dtype=torch.int32, device=A.device)
    count = torch.empty(C, dtype=torch.int32, device=A.device)
    picked = torch.empty(C, 1, k, dtype=torch.int32, device=A.device)
    no_runs = torch.zeros(C, 1, 2, dtype=torch.int32, device=A.device)
    failed = []
    for g in range(G):
        kg, a = kf_groups[g], A[:, g]
        with _tf32_matmul(a.device.type):
            sampled = torch.mm(a, kg[::step][:sample].T)
        mask_window_(sampled, step, runs)
        # The sample's window is -inf already, which is all topk_select writes over.
        taken = topk_select(sampled.view(C, 1, -1), rank, no_runs, 0, 0)
        thr = sampled.gather(1, taken.view(C, rank).long()).amin(1)
        del sampled, taken
        cand_s.fill_(float("-inf"))
        count.zero_()
        with _tf32_matmul(a.device.type):
            threshold_candidates(a, kg, thr, runs, cand_s, cand_p, count, start=pool.start, score_bytes=score_chunk_bytes)
        topk_select(cand_s.view(C, 1, cap), k, no_runs, 0, 0, out=picked)
        out[:, g] = cand_p.gather(1, picked.view(C, k).long())
        failed.append((count < k) | (count > cap))
    del cand_s, cand_p, picked
    failed = torch.stack(failed, dim=1).any(dim=1)
    if _SELECT_STATS:
        import torch.distributed as dist

        if not dist.is_initialized() or dist.get_rank() == 0:
            over = int((count > cap).sum())
            print(f"[select stats] P {P} rows {C} groups {G} cap {cap} fallback rows {int(failed.sum())} last-group overflow {over} underflow {int((count < k).sum())} mean cands {count.float().mean().item():.0f}", flush=True)
    if bool(failed.any()):
        rows = failed.nonzero().flatten()
        for r0 in range(0, rows.numel(), chunk):
            _select_rows(pool, A, kf_groups, first_tile, out, rows[r0 : r0 + chunk])


def _index_sparse(
    q_flat: torch.Tensor, k_rows: torch.Tensor, v_rows: torch.Tensor, lists: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """IndexSparse over packed queries; ``lists`` [C, G, K] are rows of k_rows / v_rows [S * G, 1, D] (k / v
    [S, G, D] viewed: position s of group g at row ``s * G + g``)."""
    C, G, K = lists.shape
    if _paired(lists):
        return _index_sparse_paired(q_flat, k_rows, v_rows, lists)
    return index_sparse_attn(q_flat, k_rows, v_rows, lists.view(C * G, K))


def _paired(lists: torch.Tensor) -> bool:
    return lists.device.type == "musa" and lists.shape[0] >= 2 and lists.shape[2] <= _PAIR_SPLIT_KEYS


def _index_sparse_into_(
    out_w: torch.Tensor,
    lse_w: torch.Tensor,
    q_flat: torch.Tensor,
    k_rows: torch.Tensor,
    v_rows: torch.Tensor,
    lists: torch.Tensor,
    tiles: TileClusterIndex,
    chunk: slice,
    *,
    q_tile: int,
) -> None:
    """IndexSparse of the ``chunk`` tiles merged in place into the window branch's ``out_w`` / ``lse_w``. On the
    paired path a pair's two segments merge into it in one pass, without the tile-order output and its unpack
    (S5000: 7.0 ms a 10 s SR layer to 2.7)."""
    C, G, _ = lists.shape
    H = out_w.shape[1]
    if _paired(lists):
        pairs = C // 2
        rows, tile_rows = tiles.rows_of(slice(chunk.start, chunk.start + 2 * pairs))
        merged = False
        if _SPARSE_KEEP_ORDER and out_w.device.type == "musa":
            # The segments stay in their longest-first order; the merge reads each block where it lies.
            segments = _paired_segments_sorted(q_flat, k_rows, v_rows, lists[: 2 * pairs])
            merged = fused_paired_lse_merge_rows_perm_(out_w, lse_w, rows, tile_rows, tiles.max_tile_size, *segments)
        if not merged:
            segments = _paired_segments(q_flat, k_rows, v_rows, lists[: 2 * pairs])
            paired_lse_merge_rows_(out_w, lse_w, rows, tile_rows, tiles.max_tile_size, *segments)
        if C == 2 * pairs:
            return
        q_flat, lists, chunk = q_flat[2 * pairs * G :], lists[2 * pairs :], slice(chunk.start + 2 * pairs, chunk.stop)
    out_s, lse_s = _index_sparse(q_flat, k_rows, v_rows, lists)
    rows, out_s, lse_s = tiles.unpack(out_s, lse_s, chunk, num_heads=H, num_groups=G, q_tile=q_tile)
    lse_merge_rows_(out_w, lse_w, rows, out_s, lse_s)


def _index_sparse_paired(
    q_flat: torch.Tensor, k_rows: torch.Tensor, v_rows: torch.Tensor, lists: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The same attention, with each pair of neighbouring tiles' agreed keys read once for both tiles.

    S5000's IndexSparse gathers its keys a row at a time and 128 query rows do not keep its MMA busy through
    that; neighbouring tiles select ~92% of the same keys, so attending the agreement with 256 rows and only the
    disagreement with 128 cuts the key traffic by a third and the time by a quarter. Every (row, key) pair is
    still scored exactly once, and the two segments merge by their lse, so the output is unchanged."""
    C, G, K = lists.shape
    pairs = C // 2
    out, lse = paired_lse_merge(*_paired_segments(q_flat, k_rows, v_rows, lists[: 2 * pairs]))
    if C == 2 * pairs:
        return out, lse
    out_r, lse_r = index_sparse_attn(q_flat[2 * pairs * G :], k_rows, v_rows, lists[2 * pairs :].reshape(-1, K))
    return torch.cat([out, out_r]), torch.cat([lse, lse_r])


def _longest_first(
    q: torch.Tensor, k_rows: torch.Tensor, v_rows: torch.Tensor, rows: torch.Tensor, used: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`index_sparse_attn` of blocks of very different key counts, in the caller's order.

    A pair agrees on 750 to 16k of its 16k keys, so a chunk's agreed and private segments are both a wide spread
    of lengths; the kernel takes a block at a time and its last wave idles through the longest one it left. Giving
    it the longest blocks first costs a gather of the key lists (2% of what the attention reads) and makes the
    S5000 SR's sparse branch a fifth faster. Blocks are independent, so every one of them is unchanged."""
    order = used.argsort(descending=True)
    out, lse = index_sparse_attn(q[order], k_rows, v_rows, rows[order], used[order])
    back = order.argsort()
    return out[back], lse[back]


def _paired_segments_sorted(
    q_flat: torch.Tensor, k_rows: torch.Tensor, v_rows: torch.Tensor, lists: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """:func:`_paired_segments` without putting the blocks back in pair order: the agreed and private segments'
    output [pairs, G, 2, Q, D] (lse [pairs, G, 2, Q]) in their longest-first order, and each pair-group block's and
    each private block's place in it (``pos_s`` [pairs * G], ``pos_p`` [pairs * G * 2]). Each segment's queries are
    gathered in that order straight from ``q_flat``, so neither the pair-major copy of the queries nor the outputs'
    unpermute is made; the attention sees the same blocks in the same order, so every value is the same."""
    C, G, K = lists.shape
    pairs = C // 2
    Q, D = q_flat.shape[1], q_flat.shape[2]
    shared, priv, shared_len, priv_len = pair_split(lists)
    q5 = q_flat[: 2 * pairs * G].view(pairs, 2, G, Q, D)  # [pair, tile of the pair, group]
    order_s = shared_len.view(-1).argsort(descending=True)  # blocks pair * G + g
    out_s, lse_s = index_sparse_attn(
        q5.permute(0, 2, 1, 3, 4)[order_s // G, order_s % G].view(-1, 2 * Q, D),
        k_rows,
        v_rows,
        shared.view(pairs * G, K)[order_s],
        shared_len.view(-1)[order_s],
    )
    order_p = priv_len.view(-1).argsort(descending=True)  # blocks (pair * G + g) * 2 + tile
    out_p, lse_p = index_sparse_attn(
        q5[order_p // (2 * G), order_p % 2, order_p // 2 % G],
        k_rows,
        v_rows,
        priv.view(2 * pairs * G, K)[order_p],
        priv_len.view(-1)[order_p],
    )
    return (
        out_s.view(pairs, G, 2, Q, D),
        lse_s.view(pairs, G, 2, Q),
        out_p.view(pairs, G, 2, Q, D),
        lse_p.view(pairs, G, 2, Q),
        order_s.argsort(),
        order_p.argsort(),
    )


def _paired_segments(
    q_flat: torch.Tensor, k_rows: torch.Tensor, v_rows: torch.Tensor, lists: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The paired attention of ``lists`` [2 * pairs, G, K]'s tiles: the agreed and the private segment's output
    [pairs, G, 2, Q, D] and lse [pairs, G, 2, Q]."""
    C, G, K = lists.shape
    pairs = C // 2
    Q, D = q_flat.shape[1], q_flat.shape[2]
    shared, priv, shared_len, priv_len = pair_split(lists)
    q_pair = q_flat[: 2 * pairs * G].view(pairs, 2, G, Q, D).transpose(1, 2).contiguous()  # [pairs, G, 2, Q, D]
    out_s, lse_s = _longest_first(
        q_pair.view(pairs * G, 2 * Q, D), k_rows, v_rows, shared.view(pairs * G, K), shared_len.view(-1)
    )
    out_p, lse_p = _longest_first(
        q_pair.view(2 * pairs * G, Q, D), k_rows, v_rows, priv.view(2 * pairs * G, K), priv_len.view(-1)
    )
    return (
        out_s.view(pairs, G, 2, Q, D),
        lse_s.view(pairs, G, 2, Q),
        out_p.view(pairs, G, 2, Q, D),
        lse_p.view(pairs, G, 2, Q),
    )


def _window_branch(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sink: Optional[torch.Tensor], key: WindowDSAKey
) -> tuple[torch.Tensor, torch.Tensor]:
    return flex_attn_with_sink(q, k, v, key.q_ranges, key.k_ranges, key.attn_type_map, key.max_seqlen_q, sink)


def _print_select_shape(pool: "WindowDSAPool", A: torch.Tensor, kf: torch.Tensor, by_threshold: bool) -> None:
    import torch.distributed as dist

    if dist.is_initialized() and dist.get_rank() != 0:
        return
    sig = (tuple(A.shape), tuple(kf.shape), pool.k, by_threshold)
    if sig in _select_shapes_seen:
        return
    _select_shapes_seen.add(sig)
    print(f"[select shape] tiles x groups x F {tuple(A.shape)} pool keys {kf.shape[0]} (P%4={kf.shape[0] % 4}) "
          f"k {pool.k} (P/k={kf.shape[0] / max(pool.k, 1):.1f}) window longest {pool.longest_run} span {pool.window_span} "
          f"threshold {by_threshold}", flush=True)


# MAGI2_DUMP_SELECT="<dir>;<lo>:<hi>:<n>[;...]": on rank 0, save the selection inputs and chunked result of the first
# <n> window_dsa calls whose largest pool has <lo> to <hi> keys (A, every pool's key features, window runs, k, start,
# the lists) to <dir>/select_<P>_<i>.pt, to replay selection variants on the model's own features. Debug only.
_DUMP_SELECT = os.environ.get("MAGI2_DUMP_SELECT", "")
_dump_select_seen: dict = {}


def _maybe_dump_select(key: "WindowDSAKey", A: torch.Tensor, key_feats: list, lists: torch.Tensor) -> None:
    if not _DUMP_SELECT:
        return
    import torch.distributed as dist

    if dist.is_initialized() and dist.get_rank() != 0:
        return
    out_dir, *specs = _DUMP_SELECT.split(";")
    largest = max(pool.end - pool.start for pool in key.pools)
    for spec in specs:
        # lo:hi:n[:every]: of the calls in range, every <every>-th (from the first), at most n of them.
        parts = [int(v) for v in spec.split(":")]
        lo, hi, n, every = parts if len(parts) == 4 else (*parts, 1)
        if lo <= largest <= hi:
            seen = _dump_select_seen.get(spec, 0)
            _dump_select_seen[spec] = seen + 1
            if seen % every or seen // every >= n:
                continue
            index = seen
            os.makedirs(out_dir, exist_ok=True)
            torch.save(
                {
                    "A": A.cpu(),
                    "kf": [kf.cpu() for kf in key_feats],
                    "pools": [
                        dict(name=p.name, start=p.start, end=p.end, k=p.k, runs=p.window_runs.cpu(), longest_run=p.longest_run, window_span=p.window_span)
                        for p in key.pools
                    ],
                    "lists": lists.cpu(),
                },
                os.path.join(out_dir, f"select_{largest}_{index}.pt"),
            )
            print(f"[dump select] {out_dir}/select_{largest}_{index}.pt: A {tuple(A.shape)} pools {[p.end - p.start for p in key.pools]}", flush=True)
            return


def window_dsa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: Optional[torch.Tensor],
    key: WindowDSAKey,
    indexer: TileIndexer,
    head_offset: int,
    projections: Optional[IndexerProjections] = None,
) -> torch.Tensor:
    """q [Sq, H, D], k / v [S, Hk, D] bf16 of this rank's heads (``[head_offset, head_offset + H)``): k / v of the
    whole dispatched sequence, q of it; ``sink`` [sink_tokens, H] fp32 or
    None; ``projections``: the indexer's weights to read, see :meth:`TileIndexer.tile_features`. Returns [Sq, H, D]."""
    out_w, lse_w = _window_branch(q, k, v, sink, key)
    if not key.pools:
        return out_w
    H = q.shape[1]
    S, G = k.shape[:2]
    hpg = H // G
    tiles = key.tiles
    on_cuda = PLATFORM.device_type == "cuda" and q.device.type == PLATFORM.device_type
    sm120 = on_cuda and PLATFORM.get_device_capability(q.device)[0] == 12
    score_chunk_bytes = _SM120_SCORE_CHUNK_BYTES if sm120 else _SCORE_CHUNK_BYTES
    sparse_chunk_rows = _SM120_SPARSE_CHUNK_ROWS if sm120 else _SPARSE_CHUNK_ROWS
    pool_keys = [_expand_kv_heads(k[pool.start : pool.end], hpg) for pool in key.pools]
    key_feats = indexer.key_features(pool_keys, hpg, head_offset, projections, chunk_rows=sparse_chunk_rows if sm120 else None)
    del pool_keys
    k_rows, v_rows = k.view(S * G, 1, k.shape[-1]), v.view(S * G, 1, v.shape[-1])
    step = max(1, sparse_chunk_rows // tiles.max_tile_size)
    # Every tile selects before any attends, so a pool's key features are read once a score chunk instead of once a
    # sparse chunk and are freed before the sparse branch allocates: a 10 s MoE SR layer's 87-tile chunks read their
    # 790 MiB of them 20 times, and S5000 selects the layer in 28 ms instead of 71. The tile features of the whole
    # sequence are a few MiB; the queries are gathered twice but projected once.
    chunks = [slice(c0, min(c0 + step, tiles.num_tiles)) for c0 in range(0, tiles.num_tiles, step)]
    features = []
    for chunk in chunks:
        q_tiles = tiles.gather_queries(q, chunk)
        features.append(indexer.tile_features(q_tiles, tiles.valid[chunk], hpg, head_offset, projections))
        del q_tiles
    A = torch.cat(features)
    del features
    lists = torch.empty(tiles.num_tiles, G, sum(pool.k for pool in key.pools), dtype=torch.int32, device=q.device)
    first = 0
    on_musa = q.device.type == "musa"
    for pool, kf in zip(key.pools, key_feats):
        musa_threshold = on_musa and 0 < _MUSA_THRESHOLD_MIN_KEYS <= pool.end - pool.start and kf.shape[-1] in _SCORE_FILTER_FEATURES
        if _SELECT_SHAPES:
            _print_select_shape(pool, A, kf, musa_threshold)
        _select(
            pool,
            A,
            kf,
            0,
            lists[..., first : first + pool.k],
            score_chunk_bytes=score_chunk_bytes,
            by_threshold=sm120,
            every_pool_by_threshold=musa_threshold,
        )
        first += pool.k
    _maybe_dump_select(key, A, key_feats, lists)
    del A, key_feats, kf
    with fp8_sparse_kv(k_rows, v_rows):
        for chunk in chunks:
            q_tiles = tiles.gather_queries(q, chunk)
            q_flat, q_tile = tiles.pack_queries(q_tiles, G)
            del q_tiles
            _index_sparse_into_(out_w, lse_w, q_flat, k_rows, v_rows, lists[chunk], tiles, chunk, q_tile=q_tile)
            del q_flat
    return out_w


def packed_window_dsa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sink: Optional[torch.Tensor],
    key: PackedWindowDSAKey,
    indexer: TileIndexer,
    head_offset: int,
    projections: Optional[IndexerProjections] = None,
) -> torch.Tensor:
    """:func:`window_dsa_attention` of every sample of the pack over its own rows; same arguments and output."""
    if len(key.keys) == 1:
        return window_dsa_attention(q, k, v, sink, key.keys[0], indexer, head_offset, projections)
    out = torch.empty_like(q)
    ends = (*key.starts[1:], q.shape[0])
    for start, end, sample_key in zip(key.starts, ends, key.keys):
        rows = slice(start, end)
        out[rows] = window_dsa_attention(q[rows], k[rows], v[rows], sink, sample_key, indexer, head_offset, projections)
    return out


def _expand_kv_heads(k: torch.Tensor, heads_per_group: int) -> torch.Tensor:
    """[S, G, D] -> [S, G * hpg, D] view: the per-query-head keys the indexer projects."""
    if heads_per_group == 1:
        return k
    S, G, D = k.shape
    return k.unsqueeze(2).expand(S, G, heads_per_group, D).reshape(S, G * heads_per_group, D)
