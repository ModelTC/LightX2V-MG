# SPDX-License-Identifier: Apache-2.0
import torch
import triton
import triton.language as tl
from torch_mlu_ops.triton.utils import get_total_core_num

from lightx2v_platform.ops.activation import SWIGLU7_ALPHA, SWIGLU7_LIMIT


@triton.jit
def _swiglu7_kernel(x, out, n, width: tl.constexpr, interleaved: tl.constexpr, alpha: tl.constexpr, limit: tl.constexpr, block: tl.constexpr):
    for i in range(tl.program_id(0), tl.cdiv(n, block), tl.num_programs(0)):
        # A Refiner projection can contain more than 2**31 elements.
        offset = i.to(tl.int64) * block
        src = 2 * offset + tl.arange(0, 2 * block)
        dst = offset + tl.arange(0, block)
        full = offset + block <= n
        if full:
            pair = tl.load(x + src)
        else:
            pair = tl.load(x + src, src < 2 * n.to(tl.int64), 0.0)
        if not interleaved:
            pair = tl.permute(tl.reshape(pair, (block // width, 2, width)), (0, 2, 1))
        gate, up = tl.split(tl.reshape(pair, (block, 2)))
        gate = tl.minimum(gate.to(tl.float32), limit)
        up = tl.minimum(limit, tl.maximum(up.to(tl.float32), -limit))
        value = gate * tl.sigmoid(gate * alpha) * (up + 1.0)
        if full:
            tl.store(out + dst, value)
        else:
            tl.store(out + dst, value, dst < n)


def swiglu7(x, interleaved=True):
    width = x.size(-1) // 2
    block = 8192
    if not interleaved and block % width:
        x = torch.stack(x.chunk(2, -1), dim=-1)
        interleaved = True
        x = x.flatten(-2)
    out = x.new_empty((*x.shape[:-1], width))
    _swiglu7_kernel[(get_total_core_num(),)](x.contiguous(), out, out.numel(), width, interleaved, SWIGLU7_ALPHA, SWIGLU7_LIMIT, block, num_warps=1, num_stages=2)
    return out
