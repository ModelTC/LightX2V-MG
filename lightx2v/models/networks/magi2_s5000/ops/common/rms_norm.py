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

"""Multi-head RMSNorm with one weight row per head and per contiguous token group (modality)."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm_kernel(
    x_ptr,
    out_ptr,
    weight_ptr,
    cu_ptr,
    weight_bias,
    eps,
    x_stride_t,
    x_stride_b,
    x_stride_h,
    out_stride_t,
    out_stride_b,
    out_stride_h,
    weight_stride_g,
    weight_stride_h,
    H: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # 400B mHC norm rows are 4 * 6144 elements: row offsets pass 2**31 beyond ~87K tokens per rank.
    t = tl.program_id(0).to(tl.int64)
    b = tl.program_id(1) // H
    h = tl.program_id(1) % H
    g = 0
    for i in tl.static_range(1, G):
        g += (t >= tl.load(cu_ptr + i)).to(tl.int32)
    x_row = x_ptr + t * x_stride_t + b * x_stride_b + h * x_stride_h
    out_row = out_ptr + t * out_stride_t + b * out_stride_b + h * out_stride_h
    w_row = weight_ptr + g * weight_stride_g + h * weight_stride_h
    d = tl.arange(0, BLOCK_D)
    acc = tl.zeros([], dtype=tl.float32)
    for start in tl.static_range(0, D, BLOCK_D):
        x = tl.load(x_row + start + d, mask=start + d < D, other=0.0).to(tl.float32)
        acc += tl.sum(x * x, axis=0)
    inv_rms = tl.rsqrt(acc / D + eps)
    for start in tl.static_range(0, D, BLOCK_D):
        mask = start + d < D
        x = tl.load(x_row + start + d, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_row + start + d, mask=mask, other=0.0).to(tl.float32)
        tl.store(out_row + start + d, x * inv_rms * (w + weight_bias), mask=mask)


def _rms_norm_meta(x, weight, cu_group_sizes, weight_bias, eps, out_dtype):
    return torch.empty(x.shape, dtype=out_dtype, device=x.device)

def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    cu_group_sizes: Optional[torch.Tensor],
    weight_bias: float,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """FP32 ``rms_norm(x) * (weight[group] + weight_bias)`` of ``x`` (tokens, batch, heads, head_dim), unit last
    stride, against ``weight`` (groups, heads, head_dim). Token ``t`` is in group ``g`` when ``cu_group_sizes[g] <= t <
    cu_group_sizes[g + 1]``; a single group ignores ``cu_group_sizes``."""
    tokens, batch, heads, head_dim = x.shape
    assert x.stride(-1) == 1 and weight.is_contiguous() and (weight.shape[0] == 1 or cu_group_sizes is not None)
    out = _rms_norm_meta(x, weight, cu_group_sizes, weight_bias, eps, out_dtype)
    if out.numel():
        _rms_norm_kernel[(tokens, batch * heads)](
            x,
            out,
            weight,
            x if cu_group_sizes is None else cu_group_sizes,
            weight_bias,
            eps,
            x.stride(0),
            x.stride(1),
            x.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            weight.stride(0),
            weight.stride(1),
            H=heads,
            D=head_dim,
            G=weight.shape[0],
            BLOCK_D=min(8192, triton.next_power_of_2(head_dim)),
        )
    return out
