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

"""Attention entries, each one MUSA kernel (see ``inference.ops.musa``)."""

from typing import Optional, Tuple

import torch

from .musa.attention import mate_flex_attn_with_sink, mate_index_sparse_attn
from .musa.lse_merge import fused_lse_merge_rows_, fused_paired_lse_merge, fused_paired_lse_merge_rows_
from .musa.pair_split import hash_pair_split
from .musa.score_filter import mutlass_threshold_candidates
from .musa.topk_select import musa_radix_topk_select

def flex_attn_with_sink(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    attn_type_map: torch.Tensor,
    max_seqlen_q: int,
    sink: Optional[torch.Tensor],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``flex_flash_attn_func`` whose softmax also counts the ``sink`` [sink_tokens, heads] fp32 logits (None: no
    sinks), the q ranges sharing a range merged. Returns the output (query's dtype) and its lse [seqlen_q, heads]
    fp32, sinks included."""
    return mate_flex_attn_with_sink(
        query, key, value, q_ranges, k_ranges, attn_type_map, max_seqlen_q, sink
    )


def topk_select(
    scores: torch.Tensor,
    k: int,
    window_runs: torch.Tensor,
    longest: int,
    span: int,
    *,
    start: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """The ``k`` largest scores of every (tile, group) of ``scores`` [C, G, P], in no order, skipping the keys of
    tile c's own window (``window_runs`` [C, NR, 2]: no run longer than ``longest``, no tile's window wider than
    ``span`` from its first key to its last, as ``window_extent`` gives them). Returns [C, G, k] int32 key rows: the
    key at position p of the pool starting ``start`` into the keys [S, G] is row ``(start + p) * G + group`` of them
    viewed [S * G], as ``index_sparse_attn`` reads them. Written to ``out`` (last dimension contiguous) if given.

    The lists are read as a set and the windowed keys are attended by the other branch, so a device may select
    rather than sort, and skip the window while reading the scores rather than writing -inf over them first.
    ``scores`` may be modified."""
    return musa_radix_topk_select(scores, k, window_runs, longest, span, start=start, out=out)


def threshold_candidates(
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
    """The candidates of a top-k by threshold: every score of ``a`` [C, F] against ``kf`` [P, F] fp32 (rows
    contiguous, any row stride) from the row's ``thr`` [C] up and outside its window ``runs`` [C, NR, 2] int32
    (relative to the pool, (0, 0) empty), appended to the row's ``cand_s`` / ``cand_p`` [C, cap] (score, ``start`` +
    pool position) and counted in ``count`` [C] int32, which goes on past ``cap`` when the buffer overflows.

    The scores are TF32 products. A device that writes them first takes ``score_bytes`` of them at a time from
    torch's GEMM, which the caller sets to TF32, and keeps a row's candidates in key order at the buffer's front; a
    device that keeps them in its GEMM's epilogue may keep them in no order anywhere in the buffer, leaving its
    other slots as they were."""
    mutlass_threshold_candidates(a, kf, thr, runs, cand_s, cand_p, count, start=start, score_bytes=score_bytes)


def index_sparse_attn(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, rows: torch.Tensor, used: Optional[torch.Tensor] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Block-sparse attention by key index: the ``Q`` query rows of block ``r`` (query ``[R, Q, D]``) attend the key /
    value rows ``rows[r]`` (``[R, K]`` int32) of ``[N, 1, D]``, or its first ``used[r]`` of them. Returns the output
    [R, Q, D] (query's dtype) and its lse [R, Q] fp32."""
    return mate_index_sparse_attn(query, key, value, rows, used)


def lse_merge_rows_(
    out_a: torch.Tensor, lse_a: torch.Tensor, rows: torch.Tensor, out_b: torch.Tensor, lse_b: torch.Tensor
) -> None:
    """Two attentions over disjoint key sets as the one attention over their union they would have been, in place:
    ``out_a`` [N, H, D] (lse ``[N, H]``) at its distinct ``rows`` [n] with ``out_b`` [n, H, D] (lse ``[n, H]``). The
    other rows of ``out_a`` are left as they are."""
    return fused_lse_merge_rows_(out_a, lse_a, rows, out_b, lse_b)


def paired_lse_merge(
    out_a: torch.Tensor, lse_a: torch.Tensor, out_b: torch.Tensor, lse_b: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Two attentions over disjoint key sets, ``[pairs, G, 2, Q, D]`` with lse ``[pairs, G, 2, Q]``, as the one
    attention over their union they would have been: ``[2 * pairs * G, Q, D]`` with lse ``[2 * pairs * G, Q]``,
    the pair unwound back into tile order. A segment whose lse is -inf contributes nothing and need not be a
    number."""
    return fused_paired_lse_merge(out_a, lse_a, out_b, lse_b)


def paired_lse_merge_rows_(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    rows: torch.Tensor,
    tile_rows: torch.Tensor,
    tile: int,
    out_s: torch.Tensor,
    lse_s: torch.Tensor,
    out_p: torch.Tensor,
    lse_p: torch.Tensor,
) -> None:
    """:func:`paired_lse_merge` of a pair attention's two segments ``[pairs, G, 2, Q, D]`` (lse ``[pairs, G, 2, Q]``)
    and :func:`lse_merge_rows_` of the result into ``out_a`` [N, H, D] (lse ``[N, H]``) in one: ``out_a``'s distinct
    ``rows`` [n] take the tiles' rows ``tile_rows`` [n] (``c * tile + m``, row m of tile c, packed as query
    ``m * H / G + h % (H / G)`` of its head h's group)."""
    return fused_paired_lse_merge_rows_(out_a, lse_a, rows, tile_rows, tile, out_s, lse_s, out_p, lse_p)


def pair_split(lists: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Key lists ``[2 * pairs, G, K]`` int32 of non-negative keys, read as sets, split into each
    neighbouring pair's intersection ``[pairs, G, K]`` and the two remainders ``[pairs, G, 2, K]``, both padded to
    K and as long as the lengths ``[pairs, G]`` / ``[pairs, G, 2]`` returned alongside them say. An odd last list
    is dropped."""
    return hash_pair_split(lists)
