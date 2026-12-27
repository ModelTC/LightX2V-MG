# SPDX-License-Identifier: Apache-2.0
import triton
import triton.language as tl

from lightx2v_platform.ops.activation import SWIGLU7_ALPHA, SWIGLU7_LIMIT


@triton.jit
def _swiglu7(x, y, alpha, limit, W: tl.constexpr, INTERLEAVED: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * B + tl.arange(0, B)
    pos = row * (2 * W) + (2 * col if INTERLEAVED else col)
    gate = tl.load(x + pos, col < W, 0.0).to(tl.float32)
    up = tl.load(x + pos + (1 if INTERLEAVED else W), col < W, 0.0).to(tl.float32)
    gate = tl.minimum(gate, limit)
    tl.store(y + row * W + col, gate * tl.sigmoid(alpha * gate) * (tl.clamp(up, -limit, limit) + 1.0), col < W)


def swiglu7(x, interleaved=True):
    half = x.size(-1) // 2
    out = x.new_empty((*x.shape[:-1], half))
    _swiglu7[(out.numel() // half, triton.cdiv(half, 1024))](x.contiguous(), out, SWIGLU7_ALPHA, SWIGLU7_LIMIT, half, interleaved, 1024)
    return out
