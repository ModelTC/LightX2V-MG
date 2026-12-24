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

"""Grouped per-token dynamic FP8 linear: one opaque op over :mod:`inference.ops.common.fp8_row_quant` and
:func:`inference.ops.fp8_rowwise_grouped_gemm`; and the SwiGLU7 MLP of two such projections, fused, as another."""

import itertools

import torch

from lightx2v.models.networks.magi2_s5000.ops import fp8_blockwise_grouped_gemm, fp8_rowwise_grouped_gemm, packed_swiglu7_gate_up_fp8
from lightx2v.models.networks.magi2_s5000.ops.common.fp8_row_quant import smoothquant_grouped_per_token_quantize
from lightx2v.models.networks.magi2_s5000.model.magi2.quant._const import FP8_MAX_VALUE

# A slab's FP8 hidden, 384 MiB: 16k rows of 400B's dense MLP (6144 -> 2 x 24576 -> 6144), whose 68k rows a rank at
# a 30 s 1440p base step then peak at +2.1 instead of +3.2 GiB with the output on an H200, as fast.
_SWIGLU7_MLP_SLAB_ELEMENTS = 16 * 1024 * 24576


def dynamic_token_quantize_reference(x: torch.Tensor, div_scale: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference implementation used by CPU tests and fallbacks."""

    normalized = x.to(torch.float32) / div_scale.to(torch.float32)
    token_scale = normalized.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / FP8_MAX_VALUE
    x_fp8 = (normalized / token_scale).clamp(-FP8_MAX_VALUE, FP8_MAX_VALUE).to(torch.float8_e4m3fn)
    return x_fp8, token_scale


def _even_group_sizes(rows: int, groups: int) -> list[int]:
    # The replay realizes the unbacked group sizes as 1 each, which do not cover the rows; split the rows evenly.
    base, remainder = divmod(rows, groups)
    return [base + int(i < remainder) for i in range(groups)]


def fp8_grouped_per_token_dynamic_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    div_scale: torch.Tensor,
    input_scale: torch.Tensor,
    rowwise_weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    group_sizes: list[int],
    out_features: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Quantize modality-contiguous [M,K] activations and execute grouped FP8 GEMMs.

    Quantize all modality-contiguous activation groups in one fused Triton launch, then run the row-wise GEMMs.
    """

    if output_dtype != torch.bfloat16:
        raise ValueError(f"Row-wise FP8 inference requires BF16 output, got {output_dtype}")
    padded_cols = (x.shape[1] + 15) // 16 * 16
    if weight.shape[1] != padded_cols:
        raise ValueError(f"Expected export-aligned FP8 weight K={padded_cols}, got {weight.shape[1]}")
    x_fp8, row_scale = smoothquant_grouped_per_token_quantize(x, div_scale, input_scale, group_sizes)
    return fp8_rowwise_grouped_gemm(
        x_fp8, row_scale, weight, rowwise_weight_scale, bias, group_sizes, out_features
    )


def _packed_swiglu7_mlp_rows(
    x: torch.Tensor,
    up_gate_weight: torch.Tensor,
    up_div_scale: torch.Tensor,
    up_input_scale: torch.Tensor,
    up_weight_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_inv_div_scale: torch.Tensor,
    down_input_scale: torch.Tensor,
    down_block_scale: torch.Tensor,
    group_sizes: list[int],
    intermediate: int,
    out_features: int,
) -> torch.Tensor:
    # The quantized input is freed before the Down GEMM's output is allocated.
    hidden, hidden_scale = packed_swiglu7_gate_up_fp8(
        *smoothquant_grouped_per_token_quantize(x, up_div_scale, up_input_scale, group_sizes),
        up_gate_weight,
        up_weight_scale,
        down_inv_div_scale,
        down_input_scale,
        group_sizes,
        intermediate,
    )
    return fp8_blockwise_grouped_gemm(hidden, hidden_scale, down_weight, down_block_scale, group_sizes, out_features)

def fp8_packed_swiglu7_mlp(
    x: torch.Tensor,
    up_gate_weight: torch.Tensor,
    up_div_scale: torch.Tensor,
    up_input_scale: torch.Tensor,
    up_weight_scale: torch.Tensor,
    down_weight: torch.Tensor,
    down_inv_div_scale: torch.Tensor,
    down_input_scale: torch.Tensor,
    down_block_scale: torch.Tensor,
    group_sizes: list[int],
    intermediate: int,
    out_features: int,
) -> torch.Tensor:
    """``down(swiglu7(up_gate(x)))`` of two dynamic-token projections, on a ``pack_swiglu7_up_gate_fp8`` Gate/Up:
    ``packed_swiglu7_gate_up_fp8`` writes the hidden in FP8, scaled a row and 128 columns at a time, for
    ``fp8_blockwise_grouped_gemm`` to read, so neither the (rows, 2 * intermediate) pre-activation nor the BF16
    hidden is ever stored.

    Rows run a slab at a time. Each row quantizes on its own scales, so a slab computes exactly its rows of the whole
    pass, while the FP8 hidden, the MLP's largest activation, never exceeds ``_SWIGLU7_MLP_SLAB_ELEMENTS``.
    """
    args = (
        up_gate_weight,
        up_div_scale,
        up_input_scale,
        up_weight_scale,
        down_weight,
        down_inv_div_scale,
        down_input_scale,
        down_block_scale,
    )
    slab_rows = max(1, _SWIGLU7_MLP_SLAB_ELEMENTS // intermediate)
    if x.shape[0] <= slab_rows:
        return _packed_swiglu7_mlp_rows(x, *args, group_sizes, intermediate, out_features)
    output = x.new_empty(x.shape[:-1] + (out_features,), dtype=torch.bfloat16)
    group_ends = list(itertools.accumulate(group_sizes))
    for start in range(0, x.shape[0], slab_rows):
        end = min(start + slab_rows, x.shape[0])
        sizes = [max(0, min(end, stop) - max(start, stop - size)) for size, stop in zip(group_sizes, group_ends)]
        output[start:end] = _packed_swiglu7_mlp_rows(x[start:end], *args, sizes, intermediate, out_features)
    return output
