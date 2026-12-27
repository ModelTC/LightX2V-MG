# SPDX-License-Identifier: Apache-2.0
"""MetaX MAGI-2 experts using MCTlass routed BF16 GEMMs."""

from functools import cache, partial

import triton
import triton.language as tl

from lightx2v_platform.ops.moe.metax_cuda.metax_mctlass_moe import MctlassExpertGemm

from . import SWIGLU7_ALPHA, SWIGLU7_LIMIT
from .grouped_moe import run_grouped_moe

_expert_gemm = cache(MctlassExpertGemm)


def clear_cache():
    _expert_gemm.cache_clear()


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


def _experts(x, ids, weights, gate_up, down, *, interleaved=False):
    gemm = _expert_gemm(len(gate_up))
    projected, layout = gemm(x.contiguous(), gate_up, ids, weights, ids.size(1))
    hidden = swiglu7(projected, interleaved).flatten(0, 1)
    del projected
    # MAGI-2 applies routing weights in FP32 after rounding the down projection to BF16.
    out, _ = gemm(hidden, down, ids, weights, 1, layout=layout)
    return out, None


grouped_moe = partial(run_grouped_moe, experts=_experts)
grouped_moe_interleaved = partial(run_grouped_moe, chunk_size=32768, experts=partial(_experts, interleaved=True))
