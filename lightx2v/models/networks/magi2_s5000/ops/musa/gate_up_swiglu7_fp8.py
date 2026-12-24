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

"""W8A8 Gate/Up GEMM whose epilogue applies SwiGLU7 and quantizes the hidden (``gate_up_swiglu7_fp8.mu``), so neither
the (rows, 2 * intermediate) BF16 pre-activation nor the BF16 hidden is ever stored.

The kernel reads Gate/Up as 64 gate rows then their 64 up rows; ``pack`` reorders an interleaved FP8 weight into that
order once, after it is loaded. Its hidden carries one scale per row and 128 columns, which only a GEMM that promotes
a scale every 128 columns of K can dequantize.
"""

import functools
import hashlib
from pathlib import Path
from typing import Optional

import torch


_BLOCK_K = 128
_PAIR_ROWS = 128
# Persistent CTAs of one launch: one per S5000 MP.
_GRID = 56


@functools.cache
def _module():
    from mate.jit import env
    from mate.jit.core import gen_jit_spec
    from mate.jit.gemm.deep_gemm.deep_gemm_utils import DEEP_GEMM_CUDA_FLAGS

    source = Path(__file__).with_name("gate_up_swiglu7_fp8.mu")
    return gen_jit_spec(
        name=f"magi2_gate_up_swiglu7_fp8_{hashlib.sha256(source.read_bytes()).hexdigest()[:12]}",
        sources=[source],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[*DEEP_GEMM_CUDA_FLAGS, "-DMARCH_TYPE=310", "-ffp-contract=off"],
        extra_include_paths=[
            env.MATE_INCLUDE_DIR,
            env.MATE_CSRC_DIR,
            env.MUTLASS_INCLUDE_DIR,
            env.MUTLASS_INCLUDE_DIR.parent / "tools" / "util" / "include",
        ],
    ).build_and_load()

@torch.no_grad()
def pack(up_gate_weight: torch.Tensor, experts: int) -> Optional[torch.Tensor]:
    """``(experts * 2 * d, k)`` gate/up-interleaved FP8 rows as ``(experts, 2 * d, k)`` in the kernel's order; None
    unless FP8 with a hidden and an intermediate size the kernel's blocks divide."""
    if (
        up_gate_weight.dtype != torch.float8_e4m3fn
        or up_gate_weight.shape[-1] % _BLOCK_K
        or (up_gate_weight.shape[0] // experts // 2) % _PAIR_ROWS
    ):
        return None
    d = up_gate_weight.shape[0] // experts // 2
    return up_gate_weight.view(experts, d // 64, 64, 2, -1).transpose(2, 3).reshape(experts, 2 * d, -1).contiguous()


def _gate_up_meta(
    x_fp8: torch.Tensor,
    row_scale: torch.Tensor,
    up_gate_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    inv_div_scale: torch.Tensor,
    input_scale: torch.Tensor,
    group_sizes: Optional[list[int]],
    intermediate: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x_fp8.shape[0]
    return (
        torch.empty(rows, intermediate, device=x_fp8.device, dtype=torch.float8_e4m3fn),
        torch.empty(rows, intermediate // _BLOCK_K, device=x_fp8.device, dtype=torch.float32),
    )
def gate_up_swiglu7(
    x_fp8: torch.Tensor,
    row_scale: torch.Tensor,
    up_gate_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    inv_div_scale: torch.Tensor,
    input_scale: torch.Tensor,
    group_sizes: Optional[list[int]],
    intermediate: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``inference.ops.packed_swiglu7_gate_up_fp8`` on a ``pack``ed Gate/Up: the SwiGLU7 hidden of the per-token
    quantized *x_fp8*, itself quantized a row and 128 columns at a time. Rows per group are the host-side sizes,
    since reading them off the device would synchronize."""
    hidden, hidden_scale = _gate_up_meta(
        x_fp8, row_scale, up_gate_weight, weight_scale, inv_div_scale, input_scale, group_sizes, intermediate
    )
    start = 0
    for group, size in enumerate([x_fp8.shape[0]] if group_sizes is None else group_sizes):
        if size:
            stop = start + size
            _module().get_function("run")(
                x_fp8[start:stop],
                up_gate_weight[group],
                row_scale[start:stop],
                weight_scale[group : group + 1],
                inv_div_scale[group],
                input_scale[group : group + 1],
                hidden[start:stop],
                hidden_scale[start:stop],
                _GRID,
            )
        start += size
    return hidden, hidden_scale
