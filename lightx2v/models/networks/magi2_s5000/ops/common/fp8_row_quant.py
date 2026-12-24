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

"""Triton per-token dynamic FP8 quantization of modality-grouped rows, for :func:`inference.ops.fp8_rowwise_grouped_gemm`.

Each row gets its own scale after SmoothQuant division by its group's ``div_scale``; the FP8 rows are padded to 16
columns, the row alignment a row-wise GEMM requires.
"""

import torch
import triton
import triton.language as tl

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM

_FP8_MAX = tl.constexpr(448.0)


@triton.jit
def _smoothquant_grouped_per_token_quant_kernel(
    x_ptr,
    div_scale_ptr,
    input_scale_ptr,
    xq_ptr,
    row_scale_ptr,
    n_cols,
    padded_cols,
    stride_x_row,
    stride_x_col,
    stride_div_group,
    stride_div_col,
    stride_input_scale,
    stride_xq_row,
    stride_xq_col,
    group0_end,
    group1_end,
    NUM_GROUPS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ALIGN: tl.constexpr,
):
    """SmoothQuant-normalize and FP8-quantize every activation row.

    n_cols and stride_x_row come divided by ALIGN, so the loads vectorize for a width like 10920 that Triton's
    divisible-by-16 specialization misses."""

    row = tl.program_id(0).to(tl.int64)
    group = tl.zeros((), dtype=tl.int32)
    if NUM_GROUPS > 1:
        group += row >= group0_end
    if NUM_GROUPS > 2:
        group += row >= group1_end

    cols = tl.arange(0, BLOCK_K)
    mask = cols < n_cols * ALIGN
    x = tl.load(x_ptr + row * stride_x_row * ALIGN + cols * stride_x_col, mask=mask, other=0.0).to(tl.float32)
    div_scale = tl.load(div_scale_ptr + group * stride_div_group + cols * stride_div_col, mask=mask, other=1.0).to(tl.float32)
    normalized = x / div_scale
    amax = tl.max(tl.where(mask, tl.abs(normalized), 0.0), axis=0)
    # Relative to the static input scale, which is multiplied back into the row scale below.
    token_scale = tl.maximum(amax, 1.0e-12) / _FP8_MAX
    quantized = tl.maximum(tl.minimum(normalized / token_scale, _FP8_MAX), -_FP8_MAX).to(tl.float8e4nv)

    # Store this token's runtime-quantized FP8 activation row.
    tl.store(xq_ptr + row * stride_xq_row + cols * stride_xq_col, quantized, mask=cols < padded_cols)
    static_input_scale = tl.load(input_scale_ptr + group * stride_input_scale).to(tl.float32)
    # Store this token's runtime activation dequant scale for the row-wise GEMM.
    tl.store(row_scale_ptr + row, token_scale * static_input_scale)


def _check_grouped_rows(x: torch.Tensor, cols: int, div_scale: torch.Tensor, group_sizes: list[int]) -> None:
    if x.device.type != PLATFORM.device_type:
        raise ValueError(f"Fused grouped per-token quantization requires {PLATFORM.device_type}, got {x.device}")
    if x.ndim != 2:
        raise ValueError(f"Expected a 2D dense activation, got shape {tuple(x.shape)}")
    if not 1 <= len(group_sizes) <= 3:
        raise ValueError(f"Expected 1-3 modality groups, got {len(group_sizes)}")
    if torch.compiler.is_compiling():
        # A compiled caller's sizes are unbacked (read off the modality dispatcher): a check, not a guard.
        torch._check(sum(group_sizes) == x.shape[0])
    elif sum(group_sizes) != x.shape[0]:
        raise ValueError(f"Group sizes {group_sizes} do not sum to token count {x.shape[0]}")
    if div_scale.shape != (len(group_sizes), cols):
        raise ValueError(f"Expected div_scale shape {(len(group_sizes), cols)}, got {tuple(div_scale.shape)}")


def _row_quant_launch(x: torch.Tensor, cols: int, group_sizes: list[int]) -> tuple[torch.Tensor, torch.Tensor, dict]:
    """The FP8 rows and row scales a quantizer of *cols* columns fills, and its launch parameters."""
    rows = x.shape[0]
    # Row-wise GEMM requires 16-byte row alignment, including SR's K=10920.
    padded_cols = (cols + 15) // 16 * 16
    xq = torch.empty((rows, padded_cols), dtype=torch.float8_e4m3fn, device=x.device)
    row_scale = torch.empty(rows, dtype=torch.float32, device=x.device)
    block_k = triton.next_power_of_2(padded_cols)
    if block_k > 65536:
        raise ValueError(f"Dense feature dimension {cols} is too large for the fused row quantizer")
    group0_end = group_sizes[0]
    group1_end = group0_end + (group_sizes[1] if len(group_sizes) > 1 else 0)
    if x.device.type == "musa":
        # A warp per 512 columns: up to 3x faster than 8 warps on S5000 for an 8K-16K wide row.
        num_warps = min(max(block_k // 512, 4), 32)
    else:
        num_warps = 8 if block_k >= 4096 else 4
    launch = dict(
        padded_cols=padded_cols,
        group0_end=group0_end,
        group1_end=group1_end,
        NUM_GROUPS=len(group_sizes),
        BLOCK_K=block_k,
        num_warps=num_warps,
    )
    return xq, row_scale, launch


def smoothquant_grouped_per_token_quantize(
    x: torch.Tensor, div_scale: torch.Tensor, input_scale: torch.Tensor, group_sizes: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 rows (zero-padded to 16 columns) and fp32 row scales of modality-contiguous *x*, in one launch."""

    _check_grouped_rows(x, x.shape[1], div_scale, group_sizes)
    rows, cols = x.shape
    xq, row_scale, launch = _row_quant_launch(x, cols, group_sizes)
    if rows == 0:
        return xq, row_scale
    padded_cols, group0_end, group1_end = launch["padded_cols"], launch["group0_end"], launch["group1_end"]
    block_k, num_warps = launch["BLOCK_K"], launch["num_warps"]
    bits = cols | x.stride(0) | 16
    align = bits & -bits
    _smoothquant_grouped_per_token_quant_kernel[(rows,)](
        x,
        div_scale,
        input_scale,
        xq,
        row_scale,
        cols // align,
        padded_cols,
        x.stride(0) // align,
        x.stride(1),
        div_scale.stride(0),
        div_scale.stride(1),
        input_scale.stride(0),
        xq.stride(0),
        xq.stride(1),
        group0_end,
        group1_end,
        NUM_GROUPS=len(group_sizes),
        BLOCK_K=block_k,
        ALIGN=align,
        num_warps=num_warps,
        num_stages=1,
    )
    return xq, row_scale
