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

"""Two attentions over disjoint keys combined into one by their lse (``lse_merge.mu``).

The merge is six torch ops over three tensors the size of the attention output, and every one of them walks HBM
where the traffic alone would allow a single pass. These do it in one.
"""

import functools
import hashlib
from pathlib import Path
from typing import Tuple

import torch

from ..common.lse_merge import torch_lse_merge_rows_, torch_paired_lse_merge, torch_paired_lse_merge_rows_


@functools.cache
def _module():
    from mate.jit import env
    from mate.jit.core import gen_jit_spec

    source = Path(__file__).with_name("lse_merge.mu")
    return gen_jit_spec(
        name=f"magi2_lse_merge_{hashlib.sha256(source.read_bytes()).hexdigest()[:12]}",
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
def fused_paired_lse_merge(
    out_a: torch.Tensor, lse_a: torch.Tensor, out_b: torch.Tensor, lse_b: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    if out_a.dtype != torch.bfloat16:
        return torch_paired_lse_merge(out_a, lse_a, out_b, lse_b)
    pairs, groups, _, queries, dim = out_a.shape
    out = torch.empty(2 * pairs * groups, queries, dim, dtype=out_a.dtype, device=out_a.device)
    lse = torch.empty(2 * pairs * groups, queries, dtype=torch.float32, device=out_a.device)
    _module().get_function("run_paired_lse_merge")(
        out_a.contiguous(), lse_a.contiguous(), out_b.contiguous(), lse_b.contiguous(), out, lse
    )
    return out, lse



@torch.no_grad()
def fused_lse_merge_rows_(
    out_a: torch.Tensor, lse_a: torch.Tensor, rows: torch.Tensor, out_b: torch.Tensor, lse_b: torch.Tensor
) -> None:
    if out_a.dtype != torch.bfloat16 or not out_a.is_contiguous():
        return torch_lse_merge_rows_(out_a, lse_a, rows, out_b, lse_b)
    _module().get_function("run_lse_merge_rows")(
        out_a, lse_a.contiguous(), rows.to(torch.int64).contiguous(), out_b.contiguous(), lse_b.contiguous()
    )



@torch.no_grad()
def fused_paired_lse_merge_rows_(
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
    if out_a.dtype != torch.bfloat16 or not out_a.is_contiguous() or out_a.shape[-1] % 8:
        return torch_paired_lse_merge_rows_(out_a, lse_a, rows, tile_rows, tile, out_s, lse_s, out_p, lse_p)
    _module().get_function("run_paired_lse_merge_rows")(
        out_a,
        lse_a.contiguous(),
        rows.to(torch.int64).contiguous(),
        tile_rows.to(torch.int64).contiguous(),
        tile,
        *(t.contiguous() for t in (out_s, lse_s, out_p, lse_p)),
    )


@torch.no_grad()
def fused_paired_lse_merge_rows_perm_(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    rows: torch.Tensor,
    tile_rows: torch.Tensor,
    tile: int,
    out_s: torch.Tensor,
    lse_s: torch.Tensor,
    out_p: torch.Tensor,
    lse_p: torch.Tensor,
    pos_s: torch.Tensor,
    pos_p: torch.Tensor,
) -> bool:
    """:func:`fused_paired_lse_merge_rows_` of segments whose blocks lie in attention order, ``pos_s`` / ``pos_p``
    giving each pair-group block's place; False (nothing done) where the fused kernel does not apply."""
    if out_a.dtype != torch.bfloat16 or not out_a.is_contiguous() or out_a.shape[-1] % 8:
        return False
    _module().get_function("run_paired_lse_merge_rows_perm")(
        out_a,
        lse_a.contiguous(),
        rows.to(torch.int64).contiguous(),
        tile_rows.to(torch.int64).contiguous(),
        tile,
        *(t.contiguous() for t in (out_s, lse_s, out_p, lse_p)),
        pos_s.to(torch.int64).contiguous(),
        pos_p.to(torch.int64).contiguous(),
    )
    return True
