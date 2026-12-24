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

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"])
def _swiglu7_kernel(
    input_ptr,
    output_ptr,
    rows,
    COLUMNS: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    COLUMN_STRIDE: tl.constexpr,
    ALPHA: tl.constexpr,
    LIMIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    # Dynamic SR tensors can address more than 2**31 input elements.
    # Promote before stride multiplication to avoid int32 offset overflow in 20s 1080p SR.
    row = tl.program_id(0).to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)[:, None]
    column = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)[None, :]
    mask = (row < rows) & (column < COLUMNS)
    offset = row * ROW_STRIDE + 2 * column * COLUMN_STRIDE
    gate = tl.load(input_ptr + offset, mask=mask, other=0).to(tl.float32)
    linear = tl.load(input_ptr + offset + COLUMN_STRIDE, mask=mask, other=0).to(tl.float32)
    gate = tl.minimum(gate, LIMIT)
    linear = tl.minimum(tl.maximum(linear, -LIMIT), LIMIT)
    output = gate * tl.sigmoid(ALPHA * gate) * (linear + 1)
    tl.store(output_ptr + row * COLUMNS + column, output, mask=mask)


def _swiglu7_meta(x: torch.Tensor, alpha: float, limit: float, output_dtype: torch.dtype) -> torch.Tensor:
    return torch.empty((*x.shape[:-1], x.shape[-1] // 2), device=x.device, dtype=output_dtype)

def swiglu7(x: torch.Tensor, alpha: float, limit: float, output_dtype: torch.dtype) -> torch.Tensor:
    """FP32 SwiGLU on interleaved gate/linear features, with 64-bit addressing."""
    if x.shape[-1] % 2:
        raise ValueError("SwiGLU requires an even feature dimension")
    output = _swiglu7_meta(x=x, alpha=alpha, limit=limit, output_dtype=output_dtype)
    if x.shape[-1] == 0:
        return output
    flat = x.reshape(-1, x.shape[-1])
    columns = x.shape[-1] // 2
    # 2D tiles keep the row/column split out of the per-element math: a 64-bit divide by a non-power-of-two width
    # costs MUSA several times the memory traffic.
    _swiglu7_kernel[(triton.cdiv(flat.shape[0], 2), triton.cdiv(columns, 1024))](
        flat,
        output,
        flat.shape[0],
        COLUMNS=columns,
        ROW_STRIDE=flat.stride(0),
        COLUMN_STRIDE=flat.stride(1),
        ALPHA=alpha,
        LIMIT=limit,
        BLOCK_M=2,
        BLOCK_N=1024,
    )
    return output
