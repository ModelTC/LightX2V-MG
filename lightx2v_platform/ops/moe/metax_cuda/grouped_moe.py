# SPDX-License-Identifier: Apache-2.0
from functools import cache, partial

from lightx2v.common.ops.moe.grouped_moe import run_grouped_moe
from lightx2v_platform.ops.activation.metax_cuda.swiglu7 import swiglu7

from .metax_mctlass_moe import MctlassExpertGemm

_expert_gemm = cache(MctlassExpertGemm)


def clear_cache():
    _expert_gemm.cache_clear()


def _experts(x, ids, weights, gate_up, down, *, interleaved=False):
    gemm = _expert_gemm(len(gate_up))
    projected, layout = gemm(x.contiguous(), gate_up, ids, weights, ids.size(1))
    hidden = swiglu7(projected, interleaved).flatten(0, 1)
    del projected
    # Apply routing weights in FP32 after rounding the down projection to BF16.
    out, _ = gemm(hidden, down, ids, weights, 1, layout=layout)
    return out, None


grouped_moe = partial(run_grouped_moe, experts=_experts)
grouped_moe_interleaved = partial(run_grouped_moe, chunk_size=32768, experts=partial(_experts, interleaved=True))
