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

"""Radix selection of a tile's k largest scores (``topk_select.cuh``), for window_dsa's key lists.

MUSA's ``torch.topk`` sorts what it selects: 23 ms over a 1080p MoE SR call's 261 x 514080 scores (k = 8192),
against 2.1 ms here, and it allocates its sorted values where this writes only the positions. Excluding the window
costs another full read and write of the scores as a ``masked_fill_``, and nothing here, because the kernel reads
the scores anyway.
"""

import functools
import hashlib
from pathlib import Path

import torch

from ..common.topk_select import radix_topk_select


@functools.cache
def _module():
    from mate.jit import env
    from mate.jit.core import gen_jit_spec

    source = Path(__file__).with_name("topk_select.mu")
    kernel = Path(__file__).parent.parent / "common" / "topk_select.cuh"
    return gen_jit_spec(
        name=f"magi2_topk_select_{hashlib.sha256(source.read_bytes() + kernel.read_bytes()).hexdigest()[:12]}",
        sources=[source],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-Od3", "-O2", "-DNDEBUG", "-fno-strict-aliasing"],
        extra_include_paths=[
            env.MATE_INCLUDE_DIR,
            env.MATE_CSRC_DIR,
            env.MUTLASS_INCLUDE_DIR,
            env.MUTLASS_INCLUDE_DIR.parent / "tools" / "util" / "include",
        ],
    ).build_and_load()

@torch.no_grad()
def musa_radix_topk_select(
    scores: torch.Tensor, k: int, window_runs: torch.Tensor, longest: int, span: int, **kwargs
) -> torch.Tensor:
    """Atomics hand out the output slots and the ties taken at the k-th largest, so a list's order and its ties change
    from run to run, and with them what the paged IndexSparse sums in which order: deterministic mode takes
    ``torch_topk_select``."""
    return radix_topk_select(_module().get_function("run"), scores, k, window_runs, longest, span, **kwargs)


