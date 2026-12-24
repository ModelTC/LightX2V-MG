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

"""Triton static-scale FP8 activation quantization, fused with the gather and SwiGLU7 around it.

Every kernel keeps the torch formulation's FP32 intermediates and clamp order, so results are bit-identical; what
it saves is the three to six full passes over the activation that the torch chain writes out.
"""

import torch
import triton
import triton.language as tl

_FP8_MAX = tl.constexpr(448.0)


@triton.jit(do_not_specialize=["rows"])
def _static_quant_kernel(x_ptr, div_ptr, out_ptr, rows, n_cols, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr):
    """``clamp(x / div_scale)`` to E4M3 on one row x column tile, with ``div_scale`` broadcast over rows."""
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    cols = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (row < rows) & (cols < n_cols)[None, :]
    div = tl.load(div_ptr + cols, mask=cols < n_cols, other=1.0)
    x = tl.load(x_ptr + row * n_cols + cols[None, :], mask=mask, other=0.0).to(tl.float32)
    q = tl.minimum(tl.maximum(x / div[None, :], -_FP8_MAX), _FP8_MAX)
    tl.store(out_ptr + row * n_cols + cols[None, :], q.to(tl.float8e4nv), mask=mask)


@triton.jit
def _gather_quant_kernel(x_ptr, token_ptr, head_ptr, expert_ptr, div_ptr, out_ptr, stride_token, stride_head, D: tl.constexpr):
    """One routed row: gather ``x[token, head]``, divide by ``div_x[expert]``, quantize to E4M3."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, D)
    token = tl.load(token_ptr + row).to(tl.int64)
    head = tl.load(head_ptr + row).to(tl.int64)
    expert = tl.load(expert_ptr + row).to(tl.int64)
    x = tl.load(x_ptr + token * stride_token + head * stride_head + cols).to(tl.float32)
    q = tl.minimum(tl.maximum(x / tl.load(div_ptr + expert * D + cols), -_FP8_MAX), _FP8_MAX)
    tl.store(out_ptr + row * D + cols, q.to(tl.float8e4nv))


@triton.jit
def _swiglu7_quant_kernel(gate_up_ptr, mul_ptr, expert_ptr, out_ptr, D, BLOCK: tl.constexpr):
    """One routed row: ``swiglu7(gate, up) * mul_h[expert]``, quantized to E4M3."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < D
    expert = tl.load(expert_ptr + row).to(tl.int64)
    gate = tl.load(gate_up_ptr + row * 2 * D + cols, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(gate_up_ptr + row * 2 * D + D + cols, mask=mask, other=0.0).to(tl.float32)
    gate = tl.minimum(gate, 7.0)
    up = tl.minimum(tl.maximum(up, -7.0), 7.0)
    hidden = gate * tl.sigmoid(1.702 * gate) * (up + 1.0) * tl.load(mul_ptr + expert * D + cols, mask=mask, other=0.0)
    hidden = tl.minimum(tl.maximum(hidden, -_FP8_MAX), _FP8_MAX)
    tl.store(out_ptr + row * D + cols, hidden.to(tl.float8e4nv), mask=mask)


def _static_quant_fp8_meta(x, div_scale):
    return torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)

def static_quant_fp8(x: torch.Tensor, div_scale: torch.Tensor) -> torch.Tensor:
    """SmoothQuant-normalize and FP8-quantize a dense activation against one group's ``div_scale``."""
    x = x.contiguous()
    out = _static_quant_fp8_meta(x, div_scale)
    if x.numel():
        cols = x.shape[-1]
        rows = x.numel() // cols
        grid = (triton.cdiv(rows, 4), triton.cdiv(cols, 512))
        _static_quant_kernel[grid](x, div_scale.float(), out, rows, cols, BLOCK_M=4, BLOCK_N=512)
    return out


def gather_quant_fp8(
    x: torch.Tensor, gather_ids: torch.Tensor, head_ids: torch.Tensor, expert_ids: torch.Tensor, div_x: torch.Tensor
) -> torch.Tensor:
    """Gather the routed rows of ``x`` (tokens, heads, d_head) in sorted order and quantize them per expert."""
    rows, d_head = gather_ids.shape[0], x.shape[-1]
    out = torch.empty(rows, d_head, device=x.device, dtype=torch.float8_e4m3fn)
    if rows:
        # Two warps a row: up to 1.5x faster than four on S5000 for a 512-2048 wide row, never slower.
        _gather_quant_kernel[(rows,)](
            x, gather_ids, head_ids, expert_ids, div_x, out, x.stride(0), x.stride(1), D=d_head, num_warps=2
        )
    return out


def swiglu7_quant_fp8(gate_up: torch.Tensor, mul_h: torch.Tensor, expert_ids: torch.Tensor) -> torch.Tensor:
    """SwiGLU7 the chunked ``[gate | up]`` GEMM output, scale by ``mul_h[expert]`` and quantize."""
    rows, d_expert = gate_up.shape[0], gate_up.shape[1] // 2
    out = torch.empty(rows, d_expert, device=gate_up.device, dtype=torch.float8_e4m3fn)
    if rows:
        _swiglu7_quant_kernel[(rows,)](gate_up, mul_h, expert_ids, out, d_expert, BLOCK=triton.next_power_of_2(d_expert))
    return out
