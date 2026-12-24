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

"""window_dsa's threshold candidates with the threshold compared in the score GEMM's epilogue (``score_filter.mu``).

A row's candidates are about 0.3% of its scores: this writes those and never the scores, so a 10 s MoE SR layer
moves 0.8 GiB of key features instead of 32 GiB of scores, and selects in one call instead of 2 GiB chunks.
"""

import functools
import hashlib
import os
from pathlib import Path

import torch

from ..common.threshold_candidates import blocked_threshold_candidates

# Indexer features of a KV group the kernel is built for (heads per group * rank).
FEATURES = frozenset({128})
# The CTAs a row block's key blocks are dealt to (key block i to CTA i mod waves), each squad of one appending to its
# own segment of a row's buffer. On the model's own features a row's candidates sit in key blocks spaced by the
# frame layout, and a wave count sharing a factor with that spacing piles them into one segment: on six layers of a
# 30 s MoE SR (8192 rows a call, 5 k slots a row) 12 and 4 waves overflowed 0.5-11% of the rows into the per-row
# fallback, 11 and 13 none; one wave never overflows but leaves the multiprocessors short of CTAs (790 ms a layer
# against 563 at 13).
_WAVES, _SEGMENT = int(os.environ.get("MAGI2_SCORE_FILTER_WAVES", "13")), 96


@functools.cache
def _module(features: int):
    from mate.jit import env
    from mate.jit.core import gen_jit_spec
    from mate.jit.gemm.deep_gemm.deep_gemm_utils import DEEP_GEMM_CUDA_FLAGS

    source = Path(__file__).with_name("score_filter.mu")
    return gen_jit_spec(
        name=f"magi2_score_filter_{features}_{hashlib.sha256(source.read_bytes()).hexdigest()[:12]}",
        sources=[source],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[*DEEP_GEMM_CUDA_FLAGS, "-DMARCH_TYPE=310", "-ffp-contract=off", f"-DMAGI2_SCORE_F={features}"],
        extra_include_paths=[
            env.MATE_INCLUDE_DIR,
            env.MATE_CSRC_DIR,
            env.MUTLASS_INCLUDE_DIR,
            env.MUTLASS_INCLUDE_DIR.parent / "tools" / "util" / "include",
        ],
    ).build_and_load()

@torch.no_grad()
def mutlass_threshold_candidates(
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
    """``inference.ops.attention.threshold_candidates`` in one TF32 GEMM whose epilogue keeps them: a row's candidates
    come in no order, in segments of its buffer whose other slots it leaves as they were, and a row whose candidates
    overflow a segment counts past the buffer. Features the kernel is not built for take the blocked GEMMs."""
    if a.shape[1] not in FEATURES:
        return blocked_threshold_candidates(a, kf, thr, runs, cand_s, cand_p, count, start=start, score_bytes=score_bytes)
    waves = max(1, min(_WAVES, cand_s.shape[1] // (2 * _SEGMENT)))
    _module(a.shape[1]).get_function("run")(a, kf, thr, runs, cand_s, cand_p, count, start, waves)
