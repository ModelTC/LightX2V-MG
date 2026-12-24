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

"""The window_dsa tile indexer's feature tails, one pass each over the BF16 projections: torch's chain of FP32
passes (cast, scale, relu, mask, sum) costs S5000 more than the projection's GEMMs, and MUSA's sum of the permuted
projection over a tile's rows comes out up to ~1e-3 of its value off, below zero for some. CPU tensors and
projections that take gradients run the torch references."""

from typing import Optional

import torch
import triton
import triton.language as tl



@triton.jit
def _tile_relu_mean_kernel(
    x,
    valid,
    out,
    scale,
    rows,
    s_x,
    s_xh,
    s_valid,
    H: tl.constexpr,
    R: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    c = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    r = tl.arange(0, BLOCK_R)
    r_ok = r < R
    total = tl.zeros([BLOCK_R], dtype=tl.float32)
    count = tl.zeros([BLOCK_M], dtype=tl.float32)
    for m0 in range(0, rows, BLOCK_M):
        m = m0 + tl.arange(0, BLOCK_M)
        m_ok = m < rows
        keep = tl.load(valid + c * s_valid + m, mask=m_ok, other=0).to(tl.float32)
        v = tl.load(x + (c * rows + m)[:, None] * s_x + h * s_xh + r[None, :], mask=m_ok[:, None] & r_ok[None, :], other=0.0)
        total += tl.sum(tl.maximum(v.to(tl.float32) * scale, 0.0) * keep[:, None], axis=0)
        count += keep
    tl.store(out + (c * H + h) * R + r, total / tl.maximum(tl.sum(count, axis=0), 1.0), mask=r_ok)


@triton.jit
def _relu_float_kernel(x, y, n, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < n
    tl.store(y + i, tl.maximum(tl.load(x + i, mask=ok, other=0.0).to(tl.float32), 0.0), mask=ok)


def _takes_grad(x: torch.Tensor) -> bool:
    return torch.is_grad_enabled() and x.requires_grad


def tile_relu_mean(x: torch.Tensor, valid: torch.Tensor, scale: float) -> torch.Tensor:
    """``x`` [C * M, H, R] (C tiles of M rows, R contiguous), ``valid`` [C, M] bool -> [C, H, R] FP32: each tile's
    mean over its valid rows of relu(fp32(x) * scale), zero for a tile without any."""
    if x.is_cpu or _takes_grad(x) or x.stride(-1) != 1:
        return tile_relu_mean_ref(x, valid, scale)
    C, M = valid.shape
    _, H, R = x.shape
    valid = valid.contiguous()
    out = torch.empty(C, H, R, device=x.device, dtype=torch.float32)
    if out.numel():
        _tile_relu_mean_kernel[(C, H)](
            x,
            valid,
            out,
            scale,
            M,
            x.stride(0),
            x.stride(1),
            valid.stride(0),
            H=H,
            R=R,
            BLOCK_M=min(triton.next_power_of_2(M), 128),
            BLOCK_R=triton.next_power_of_2(R),
            num_warps=8,
        )
    return out


def tile_relu_mean_ref(x: torch.Tensor, valid: torch.Tensor, scale: float) -> torch.Tensor:
    C, M = valid.shape
    xf = x.float().mul_(scale).relu_().view(C, M, *x.shape[1:])
    mask = valid.to(xf.dtype)[:, :, None, None]
    return (xf * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def relu_float(x: torch.Tensor) -> torch.Tensor:
    """relu(x) in FP32, laid out as ``x`` when it is dense in any order of its dimensions."""
    y = torch.empty_like(x, dtype=torch.float32)
    if x.is_cpu or _takes_grad(x) or y.stride() != x.stride():
        return x.float().relu_()
    if x.numel():
        _relu_float_kernel[(triton.cdiv(x.numel(), 4096),)](x, y, x.numel(), BLOCK=4096, num_warps=8)
    return y


def project_relu(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, *, out_dtype: torch.dtype, chunk_rows: Optional[int] = None
) -> torch.Tensor:
    """``x`` [S, H, D] -> relu(P2 relu(P1 x)) [S, H, R] in ``out_dtype``, head h of a row projected by ``w1``
    [H, D, hidden] and ``w2`` [H, hidden, R]: the tile indexer's features of a sequence's rows, relu'd and rounded
    where the BMM chain the reference runs rounds.

    ``chunk_rows`` bounds the rows that chain projects at once, and with them its transient.
    """
    return project_relu_ref(x, w1, w2, out_dtype=out_dtype, chunk_rows=chunk_rows)


def project_relu_ref(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, *, out_dtype: torch.dtype, chunk_rows: Optional[int] = None
) -> torch.Tensor:
    def project(rows: torch.Tensor) -> torch.Tensor:
        # bmm reads x [S, H, D] a head at a time where it lies; einsum copies it head-major first (S5000).
        return torch.bmm(torch.relu(torch.bmm(rows.transpose(0, 1), w1)), w2).transpose(0, 1)

    if chunk_rows is None or x.shape[0] <= chunk_rows:
        projected = project(x)
        return relu_float(projected) if out_dtype == torch.float32 else projected.relu_().to(out_dtype)
    # Fill the result straight from the chunks to bound the projection's workspace.
    out = x.new_empty((x.shape[0], x.shape[1], w2.shape[-1]), dtype=out_dtype)
    for source, target in zip(x.split(chunk_rows), out.split(chunk_rows)):
        target.copy_(project(source))
    return out.relu_()
