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

"""mHC's projection GEMM on MUSA, for ``inference.ops.common.mhc.mhc_pre``: MATE's TF32 ``mhc_prenorm_gemm_sqrsum``
projects every row onto the RMSNorm-folded phi while summing its squares, split over K."""

import functools

import os

from typing import Optional

import torch
from mate.hyperconnection import mhc_prenorm_gemm_sqrsum
from mate.jit.gemm.deep_gemm.hyperconnection import get_hyperconnection_module, select_hc_prenorm_config
from mate.mate_runtime import resolve_num_mps


# The K splits mate_mhc_prenorm_gemm_sqrsum passes, and row counts that reach each tile config MATE picks.
_SPLITS = (8, 16, 32)
_PROBE_ROWS = (*range(1, 65), *range(96, 1 << 17, 32))


@functools.cache
def _build_every_config(n: int, num_mps: int) -> None:
    """Load each kernel MATE's prenorm GEMM can pick for *n* output columns, building it if it is new.

    MATE builds one kernel per tile config (~16 s on S5000) on the first call that picks it, by that call's row count.
    mHC projects each modality group apart, so a rank whose shard holds a few rows of a modality picks a config the
    warmup never did, and builds it mid-request while the other ranks wait in the next collective."""
    seen = set()
    for splits in _SPLITS:
        for m in _PROBE_ROWS:
            config = select_hc_prenorm_config(m, n, splits, num_mps)
            if (config.tile_m, config.stages) not in seen:
                seen.add((config.tile_m, config.stages))
                get_hyperconnection_module(m, n, splits, num_mps)

# The K split sets the order in which each row's projection is summed, so it must not follow the rows one rank happens
# to hold: under CP 16 a rank holds half the rows it holds under CP 8, the video group fell below the threshold, took
# 32 splits instead of 8, and the last bits of every video row's mHC input changed, which the denoise grew into another
# video (16 cards vs 8, 2026-12-06). The split is decided from the rows the group has on the CP-8 rank holding this
# rank's rows (``ref_rows``, counted by the model from the whole sequence), so one node keeps its numerics and two
# nodes match it. Rows x CP / 8 is only a fallback: it misses a group that sits in one half of a CP-8 rank, as the
# video rows do where the target video ends and the references begin (3 reference images, 10 s: 16 cards took 8
# splits on a rank where 8 cards took 32). MAGI2_MHC_SPLIT_REF_CP=0 restores the per-rank rule.
_SPLIT_REF_CP = int(os.environ.get("MAGI2_MHC_SPLIT_REF_CP", "8") or 0)


def split_ref_cp() -> int:
    """The CP size whose rows decide the mHC K split, 0 for this rank's own rows."""
    return _SPLIT_REF_CP


def _cp_size() -> int:
    from lightx2v.models.networks.magi2_s5000.distributed import psm

    return psm.get_world_size("cp") if psm.is_initialized() else 1


def mate_mhc_prenorm_gemm_sqrsum(
    x: torch.Tensor, weight: torch.Tensor, num_groups: int, ref_rows: Optional[int] = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """``ref_rows``: the group's rows on the CP-8 rank holding these rows, which decide the K split."""
    # Tuned on S5000: 8 K-splits fill the MPs once rows are plentiful.
    rows = len(x)
    if ref_rows is not None:
        rows = ref_rows
    else:
        cp = _cp_size() if _SPLIT_REF_CP else 1
        if _SPLIT_REF_CP and cp > _SPLIT_REF_CP:
            rows = rows * cp // _SPLIT_REF_CP
    splits = 8 if rows >= 7662 else (16 if num_groups == 1 else 32)
    _build_every_config(len(weight), resolve_num_mps(x.device))
    return mhc_prenorm_gemm_sqrsum(x, weight, split_k=splits, return_partials=True)
