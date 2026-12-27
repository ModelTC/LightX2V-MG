# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_kernel(src, dst, eps, width: tl.constexpr, BLOCK: tl.constexpr):
    cols = tl.arange(0, BLOCK)
    offset = tl.program_id(0).to(tl.int64) * width + cols
    x = tl.load(src + offset, cols < width, other=0.0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, 0) * (1.0 / width) + eps)
    tl.store(dst + offset, x * scale, cols < width)


def unscaled_rms(x, eps):
    rows, width = x.shape
    out = torch.empty(x.shape, device=x.device, dtype=torch.float32)
    _rms_kernel[(rows,)](x.contiguous(), out, eps, width, triton.next_power_of_2(width), num_warps=8, enable_fp_fusion=False)
    return out
