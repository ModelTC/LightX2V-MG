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

"""The dense rect of a sparse attention: a key range that back-to-back query ranges all read whole, split off as
one dense attention call and merged back into the rest by lse."""

import collections
from bisect import bisect_right
from typing import Optional

import triton
import triton.language as tl

# A key range that back-to-back query ranges all read whole (the MoE SR's LR stream and reference images, ~88% of its
# window_dsa pairs) runs as one dense call over those rows, merged by lse. Each of its rows then saves what the general
# kernel (MATE's paged one, FFA) spends on those keys over the dense kernel, and pays the merge: the split pays off
# past a number of keys, whatever the rows or the rect's share of the pairs, which each platform sets (``min_keys``).

# Tokens a program of merge_dense_rect_kernel merges, one head. The merge moves bytes and no more: 16-64 rows on 8 warps all
# merge a 30 s SR layer's 636,832 tokens x 3 heads at a copy's rate, 1.2-1.3 ms on S5000 and 0.37 on H200; fewer
# warps a row spill (128 rows on 2 warps, 21 ms on S5000).
MERGE_ROWS = 64


def find_dense_rect(rects: list, min_keys: int, keyless_rows: bool = False) -> Optional[tuple[int, int, int, int]]:
    """(q_start, q_end, k_start, k_end): of the key ranges of at least ``min_keys`` keys, the one that back-to-back q
    ranges covering ``[q_start, q_end)`` read whole, of most pairs, if no other range of those rows reads any of its
    keys (each pair counted once across the two calls); else None. Rows that read no other keys stay out of it, as
    every row of the paged call needs keys (the MoE SR's LR stream without references), unless ``keyless_rows``: the
    general kernel takes rows without keys."""
    rows_of = collections.defaultdict(list)
    for q_start, q_end, k_start, k_end in rects:
        if k_end - k_start >= min_keys:
            rows_of[k_start, k_end].append((q_start, q_end))
    best, best_pairs = None, 0
    for (k_start, k_end), q in rows_of.items():
        q.sort()
        if not all(b[0] == a[1] for a, b in zip(q, q[1:])):
            continue
        if keyless_rows:
            stretches = [(q[0][0], q[-1][1])]
        else:
            stretches = _stretches_reading_keys([r for r in rects if r[2:] != (k_start, k_end)], q)
        for q_start, q_end in stretches:
            if (q_end - q_start) * (k_end - k_start) > best_pairs:
                best, best_pairs = (q_start, q_end, k_start, k_end), (q_end - q_start) * (k_end - k_start)
    if best is None:
        return None
    q_start, q_end, k_start, k_end = best
    if any(r[2:] != best[2:] and r[0] < q_end and q_start < r[1] and r[2] < k_end and k_start < r[3] for r in rects):
        return None
    return best


def _stretches_reading_keys(rects: list, q_ranges: list) -> list:
    """The stretches of back-to-back ``q_ranges`` whose rows all read some key of ``rects``."""
    keyed = []
    for q_start, q_end, _, _ in sorted(rects):
        if keyed and q_start <= keyed[-1][1]:
            keyed[-1][1] = max(keyed[-1][1], q_end)
        else:
            keyed.append([q_start, q_end])
    starts = [a for a, _ in keyed]
    stretches, current = [], None
    for q_start, q_end in q_ranges:
        i = bisect_right(starts, q_start) - 1
        if i >= 0 and keyed[i][1] >= q_end:
            current = [q_start, q_end] if current is None else [current[0], q_end]
            continue
        if current is not None:
            stretches.append(tuple(current))
        current = None
    if current is not None:
        stretches.append(tuple(current))
    return stretches


def in_dense_rect(rect: tuple, dense_rect: tuple) -> bool:
    return rect[2:] == dense_rect[2:] and dense_rect[0] <= rect[0] and rect[1] <= dense_rect[1]


def merge_dense_rect(y, y_lse, o, lse):
    """:func:`merge_dense_rect_kernel` of the dense rect's rows ``y`` [tokens, H, D] / ``y_lse`` [tokens, H] and the dense call's
    ``o`` [KV heads, GROUP * tokens, D] / ``lse`` [KV heads, GROUP * tokens]."""
    tokens, heads, dim = y.shape
    assert y.is_contiguous() and y_lse.is_contiguous() and o.stride(2) == 1
    merge_dense_rect_kernel[(triton.cdiv(tokens, MERGE_ROWS), heads)](
        y,
        y_lse,
        o,
        lse,
        tokens,
        o.stride(1),
        o.stride(0),
        lse.stride(1),
        lse.stride(0),
        H=heads,
        GROUP=heads // o.shape[0],
        D=dim,
        BLOCK=MERGE_ROWS,
        num_warps=8,
    )


@triton.jit(do_not_specialize=["tokens"])
def merge_dense_rect_kernel(
    y,
    y_lse,
    o,
    lse,
    tokens,
    s_ot,
    s_oh,
    s_lt,
    s_lh,
    H: tl.constexpr,
    GROUP: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Token ``t``, head ``h`` of ``y`` [tokens, H, D] / ``y_lse`` [tokens, H] merged in place with ``o`` / ``lse``,
    where it is row ``h % GROUP * tokens + t`` of KV head ``h // GROUP``, by their lse. One head a program, so its
    reads of ``o`` are contiguous."""
    t = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1)
    mask = t < tokens
    r = h % GROUP * tokens + t
    a = tl.load(y_lse + t * H + h, mask=mask, other=0.0)
    b = tl.load(lse + h // GROUP * s_lh + r * s_lt, mask=mask, other=0.0).to(tl.float32)
    m = tl.maximum(a, b)
    wa, wb = tl.exp(a - m), tl.exp(b - m)
    total = wa + wb
    d = tl.arange(0, D)[None, :]
    yp = y + (t * H + h)[:, None] * D + d
    x = tl.load(yp, mask=mask[:, None], other=0.0).to(tl.float32)
    z = tl.load(o + (h // GROUP * s_oh + r * s_ot)[:, None] + d, mask=mask[:, None], other=0.0).to(tl.float32)
    merged = (x * wa[:, None] + z * wb[:, None]) / total[:, None]
    # y is merged in place, and a warp's stores need not cover the rows its loads did: without the barrier one may
    # overwrite rows another has yet to read (BLOCK 64 / 8 warps on S5000, 64 / 4 and 128 / 8 on the 5090).
    tl.debug_barrier()
    tl.store(yp, merged.to(y.dtype.element_ty), mask=mask[:, None])
    tl.store(y_lse + t * H + h, m + tl.log(total), mask=mask)
