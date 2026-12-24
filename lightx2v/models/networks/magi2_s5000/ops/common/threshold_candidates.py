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

"""The candidates of a top-k by threshold: the scores of a row from its threshold up, outside its window, appended
to the row's buffer in key order, a block of scores at a time; and the window masked out of sampled scores. The exact top-k of the
candidates is the row's top-k once the buffer holds at least k of them and lost none."""

import torch
import triton
import triton.language as tl


@triton.jit
def _windowed(pos, runs, row, num_runs, lo_pos, hi_pos):
    """Whether each of ``pos`` (all in [lo_pos, hi_pos)) lies in one of the row's runs [lo, hi)."""
    inside = pos < 0
    for r in range(num_runs):
        lo = tl.load(runs + (row * num_runs + r) * 2)
        hi = tl.load(runs + (row * num_runs + r) * 2 + 1)
        if (lo < hi_pos) & (hi > lo_pos):
            inside |= (pos >= lo) & (pos < hi)
    return inside


@triton.jit
def _mask_window_kernel(scores, s_row, n, step, runs, num_runs, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    pos = col * step
    first = tl.program_id(1) * BLOCK * step
    inside = _windowed(pos, runs, row, num_runs, first, first + BLOCK * step) & (col < n)
    tl.store(scores + row * s_row + col, float("-inf"), mask=inside)


@triton.jit
def _keep_kernel(scores, s_row, n, p0, thr, runs, num_runs, cand_s, cand_p, count, cap, start, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    t = tl.load(thr + row)
    held = tl.load(count + row)
    for c0 in range(0, n, BLOCK):
        col = c0 + tl.arange(0, BLOCK)
        s = tl.load(scores + row * s_row + col, mask=col < n, other=float("-inf"))
        keep = s >= t
        if tl.sum(keep.to(tl.int32), axis=0) > 0:
            keep &= ~_windowed(p0 + col, runs, row, num_runs, p0 + c0, p0 + c0 + BLOCK)
            at = held + tl.cumsum(keep.to(tl.int32), axis=0) - 1
            ok = keep & (at < cap)
            tl.store(cand_s + row * cap + at, s, mask=ok)
            tl.store(cand_p + row * cap + at, start + p0 + col, mask=ok)
            held += tl.sum(keep.to(tl.int32), axis=0)
    tl.store(count + row, held)


_BLOCK = 2048


def mask_window_(scores: torch.Tensor, step: int, runs: torch.Tensor) -> None:
    """``scores`` [C, n] fp32 of the keys at ``j * step`` in place: those inside a row's window runs ``runs``
    [C, NR, 2] int32 (relative to the pool, (0, 0) empty) to -inf."""
    C, n = scores.shape
    if C and n and runs.shape[1]:
        _mask_window_kernel[(C, triton.cdiv(n, _BLOCK))](
            scores, scores.stride(0), n, step, runs, runs.shape[1], BLOCK=_BLOCK, num_warps=4
        )


def keep_candidates(
    scores: torch.Tensor,
    p0: int,
    thr: torch.Tensor,
    runs: torch.Tensor,
    cand_s: torch.Tensor,
    cand_p: torch.Tensor,
    count: torch.Tensor,
    start: int,
) -> None:
    """Append the scores [C, n] fp32 of the pool keys [p0, p0 + n) from each row's ``thr`` [C] up and outside its
    ``runs`` [C, NR, 2] to the row's ``cand_s`` / ``cand_p`` [C, cap] (score, ``start`` + pool position), counting
    them in ``count`` [C] int32, which goes on past ``cap`` when the buffer overflows. A row's candidates come in
    key order: the lists the exact top-k of them gives are the same every run."""
    C, n = scores.shape
    if C and n:
        _keep_kernel[(C,)](
            scores,
            scores.stride(0),
            n,
            p0,
            thr,
            runs,
            runs.shape[1],
            cand_s,
            cand_p,
            count,
            cand_s.shape[1],
            start,
            BLOCK=_BLOCK,
            num_warps=2,
        )


def blocked_threshold_candidates(
    a: torch.Tensor,
    kf: torch.Tensor,
    thr: torch.Tensor,
    runs: torch.Tensor,
    cand_s: torch.Tensor,
    cand_p: torch.Tensor,
    count: torch.Tensor,
    *,
    start: int,
    score_bytes: int,
) -> None:
    """``inference.ops.attention.threshold_candidates`` as score GEMMs of a block of keys at a time, each block's
    candidates appended by :func:`keep_candidates`."""
    C, P = a.shape[0], kf.shape[0]
    block = min(P, max(1, score_bytes // (C * 4)) // 128 * 128 or 128)
    scores = torch.empty(C, block, dtype=torch.float32, device=a.device)
    for p0 in range(0, P, block):
        n = min(block, P - p0)
        torch.mm(a, kf[p0 : p0 + n].T, out=scores[:, :n])
        keep_candidates(scores[:, :n], p0, thr, runs, cand_s, cand_p, count, start)
