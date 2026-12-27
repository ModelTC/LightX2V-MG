# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from lightx2v_platform.ops.activation import SWIGLU7_ALPHA, SWIGLU7_LIMIT


@triton.jit
def _swiglu7_kernel(x_ptr, out_ptr, n_rows, half_cols: tl.constexpr, alpha, limit, INTERLEAVED: tl.constexpr, BLOCK_C: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1) * BLOCK_C
    offs = col_block + tl.arange(0, BLOCK_C)
    mask = offs < half_cols
    base_in = row * (2 * half_cols) + (2 * offs if INTERLEAVED else offs)
    g = tl.load(x_ptr + base_in, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + base_in + (1 if INTERLEAVED else half_cols), mask=mask, other=0.0).to(tl.float32)
    g = tl.minimum(g, limit)
    u = tl.minimum(tl.maximum(u, -limit), limit)
    sigmoid = tl.sigmoid(alpha * g) if INTERLEAVED else tl.div_rn(1.0, 1.0 + libdevice.exp(-alpha * g))
    val = g * sigmoid * (u + 1.0)
    tl.store(out_ptr + row * half_cols + offs, val.to(out_ptr.dtype.element_ty), mask=mask)


def swiglu7(x, interleaved=True):
    if not x.is_contiguous():
        x = x.contiguous()
    out_shape = (*x.shape[:-1], x.shape[-1] // 2)
    out = torch.empty(out_shape, dtype=x.dtype, device=x.device)
    half_cols = out_shape[-1]
    n_rows = x.numel() // x.shape[-1]
    block_c = min(1024, triton.next_power_of_2(half_cols))
    _swiglu7_kernel[(n_rows, triton.cdiv(half_cols, block_c))](
        x,
        out,
        n_rows,
        half_cols=half_cols,
        INTERLEAVED=interleaved,
        alpha=SWIGLU7_ALPHA,
        limit=SWIGLU7_LIMIT,
        BLOCK_C=block_c,
        num_warps=4,
    )
    return out
