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

"""The torch chain behind ``inference.ops.attention.topk_select``: mask the window away, then sort and cut; and the
dispatch to the radix kernel (``topk_select.cuh``) MUSA and CUDA build it into."""

import functools
import math
import os
from typing import Optional

import torch

# The radix kernel's candidate buffer: rows whose k-th largest's bin holds more keys take another read of the row
# a byte at a time until it fits. The MoE SR's bins hold ~11K of 514K keys, 43K at most; S5000 selects for ~1000
# rows a call.
_CANDIDATE_BYTES = 256 << 20
_MIN_CANDIDATES, _MAX_CANDIDATES = 4096, 1 << 15
# Blocks a multiprocessor's worth of rows' reads are spread over, and the fewest keys a block reads.
_BLOCKS_PER_SM, _MIN_SLICE = 32, 8192
# The kernel's per-row state words and a row's sample (``topk_select.cuh``). A row's threshold is the sampled key
# of rank m + _SAMPLE_SIGMAS * sqrt(m), m = k * _SAMPLE_KEYS / p the sampled keys expected among its k largest,
# which leaves ~1.5 k candidates for the MoE SR's k = 8192 of 514080; rows shorter than _SAMPLED_ROW, or with k
# past p / 8, are read twice instead.
_STATE_WORDS, _SAMPLE_KEYS, _SAMPLE_SIGMAS, _SAMPLED_ROW = 10, 8192, 6.0, 1 << 16
# The candidates a block of a sampled row's read is expected to keep: three quarters of the kernel's FILTER_STAGE,
# past which a block's keys spill a global atomic each.
_FILTER_KEPT = 3072
# MAGI2_TOPK_SAMPLED_ROOM (default on): a sampled row's candidate buffer is sized from its sample rather than only
# from the flat _CANDIDATE_BYTES share. ``sample`` sends a row to the two-pass path up front when the sampled keys above
# its 12-bit floor, scaled to the row, would fill more than 4/5 of the buffer, and that count runs past the rank by the
# floor bin's share; the base's 2 GiB score chunks (20 s: 4754 rows of 112896 keys, 30 s: 3187 of 168448) took the two
# passes on every row with their 7K / 10.5K shares. Twice the rank's expected candidates clears it on the real 30 s
# scores (every row sampled, ~12.3K candidates at most) and costs 0.5-0.8 GB a call; the kept keys are the same.
_SAMPLED_ROOM = os.environ.get("MAGI2_TOPK_SAMPLED_ROOM", "1") == "1"
_SAMPLED_MARGIN = 2.0


def _sample_rank(scores: torch.Tensor, k: int) -> int:
    p = scores.shape[-1]
    if p < _SAMPLED_ROW or 8 * k > p or p % 4 or scores.stride(0) % 4 or scores.stride(1) % 4 or scores.data_ptr() % 16:
        return 0
    m = k * _SAMPLE_KEYS / p
    return min(_SAMPLE_KEYS, math.ceil(m + _SAMPLE_SIGMAS * math.sqrt(m)))


def window_extent(runs: torch.Tensor) -> tuple[int, int]:
    """(longest run, longest span from a tile's first window key to its last) of window runs [C, NR, 2], whose
    empty runs are (0, 0); one host sync."""
    if not runs.numel():
        return 0, 0
    runs = runs.to(torch.int64)
    nonempty = runs[..., 1] > runs[..., 0]
    first = torch.where(nonempty, runs[..., 0], torch.iinfo(torch.int64).max).amin(-1)
    last = torch.where(nonempty, runs[..., 1], 0).amax(-1)
    longest = (runs[..., 1] - runs[..., 0]).max()
    span = (last - first).clamp(min=0).max()
    return tuple(int(x) for x in torch.stack([longest, span]).tolist())


def fill_window(scores: torch.Tensor, runs: torch.Tensor, longest: int) -> None:
    """scores [C, G, P] in place: every key of tile c's window runs (relative to the pool, none longer than
    ``longest``) to -inf."""
    if longest <= 0:
        return
    c, _, p = scores.shape
    lengths = (runs[..., 1] - runs[..., 0]).to(torch.int64)
    offsets = torch.arange(longest, device=scores.device, dtype=torch.int64)
    idx = runs[..., :1].to(torch.int64) + offsets  # [c, NR, longest]
    idx = torch.where(offsets < lengths[..., None], idx, p).reshape(c, -1)
    mask = torch.zeros(c, p + 1, dtype=torch.bool, device=scores.device).scatter_(1, idx, True)[:, :p]
    scores.masked_fill_(mask[:, None, :], float("-inf"))


def torch_topk_select(
    scores: torch.Tensor,
    k: int,
    window_runs: torch.Tensor,
    longest: int,
    span: int,
    *,
    start: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    fill_window(scores, window_runs, longest)
    groups = scores.shape[1]
    group = torch.arange(groups, device=scores.device).view(1, groups, 1)
    rows = (scores.topk(k, dim=-1, sorted=False).indices + start) * groups + group
    return rows.to(torch.int32) if out is None else out.copy_(rows)


@functools.cache
def _multiprocessors(device: torch.device) -> int:
    return getattr(torch, device.type).get_device_properties(device).multi_processor_count


def radix_topk_select(
    run,
    scores: torch.Tensor,
    k: int,
    window_runs: torch.Tensor,
    longest: int,
    span: int,
    *,
    start: int = 0,
    out: Optional[torch.Tensor] = None,
    slices: int = 0,
) -> torch.Tensor:
    """``inference.ops.attention.topk_select`` by the radix kernel's ``run`` on fp32 scores, each row's reads shared by
    ``slices`` blocks (0: enough to fill the device, and a sampled row's blocks' candidates their stage); other
    dtypes fall back to ``torch.topk``."""
    if scores.dtype != torch.float32:
        return torch_topk_select(scores, k, window_runs, longest, span, start=start, out=out)
    c, groups, p = scores.shape
    rows, device = c * groups, scores.device
    rank = _sample_rank(scores, k)
    if not slices and not rank and p < _SAMPLED_ROW and rows >= _multiprocessors(device):
        slices = 1  # enough rows to fill the device a block a row, each taking every pass in one launch
    if not slices:
        slices = -(-_BLOCKS_PER_SM * _multiprocessors(device) // max(rows, 1))
        slices = max(1, min(max(slices, -(-rank * p // (_SAMPLE_KEYS * _FILTER_KEPT))), p // _MIN_SLICE))
    capacity = max(_MIN_CANDIDATES, min(_MAX_CANDIDATES, _CANDIDATE_BYTES // (8 * max(rows, 1))))
    if rank and _SAMPLED_ROOM:
        capacity = max(capacity, min(_MAX_CANDIDATES, math.ceil(_SAMPLED_MARGIN * rank * p / _SAMPLE_KEYS)))
    if out is None:
        out = torch.empty(c, groups, k, dtype=torch.int32, device=device)
    hist = torch.zeros(rows, 4096, dtype=torch.int32, device=device)
    state = torch.empty(rows, _STATE_WORDS, dtype=torch.int32, device=device)
    bits = torch.empty(c, max(-(-span // 32), 1), dtype=torch.int32, device=device)
    bases = torch.empty(c, dtype=torch.int32, device=device)
    candidates = torch.empty(2, rows, capacity, dtype=torch.int32, device=device)
    run(scores, window_runs.contiguous(), out, start, longest, span, hist, state, bits, bases, *candidates, slices, rank)
    return out
