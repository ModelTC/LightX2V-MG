# SPDX-License-Identifier: Apache-2.0
from functools import partial

import torch_mlu_ops as tmo

from lightx2v.common.ops.moe.grouped_moe import run_grouped_moe
from lightx2v_platform.ops.activation.cambricon_mlu.swiglu7 import swiglu7


def _experts(x, ids, probs, gate_up, down):
    experts = len(gate_up)
    expand, combine, counts, _ = tmo.moe_gen_idx(ids.int().contiguous(), experts)
    hidden = tmo.group_gemm(x.contiguous(), gate_up, counts, expand, None, None, None, len(x))
    act = swiglu7(hidden, interleaved=False)
    del hidden
    values = tmo.group_gemm(act, down, counts, None, None, None, None, len(x))
    del act
    return tmo.moe_combine_result(values, probs, combine, None, None, 0, experts)


grouped_moe = partial(run_grouped_moe, experts=_experts, fused_combine=True)
