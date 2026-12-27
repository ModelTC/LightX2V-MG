# SPDX-License-Identifier: Apache-2.0
from functools import partial

import torch
import torch_mlu_ops as tmo

from lightx2v_platform.ops.activation.cambricon_mlu.swiglu7 import swiglu7


def _expert_head(x, ids, probs, gate_up, down, interleaved):
    experts = len(gate_up)
    expand, combine, counts, _ = tmo.moe_gen_idx(ids.int().contiguous(), experts)
    hidden = tmo.group_gemm(x.contiguous(), gate_up, counts, expand, None, None, None, len(x))
    act = swiglu7(hidden, interleaved)
    values = tmo.group_gemm(act, down, counts, None, None, None, None, len(x))
    return tmo.moe_combine_result(values, probs, combine, None, None, 0, experts)


def grouped_moe(x, ids, probs, gate_up, down, chunk_size, *, interleaved=False):
    tokens, heads, _ = x.shape
    experts = gate_up.size(0) // heads
    step = chunk_size or max(1, tokens)
    out = torch.empty_like(x)
    for h in range(heads):
        rows = slice(h * experts, (h + 1) * experts)
        for start in range(0, tokens, step):
            chunk = slice(start, start + step)
            out[chunk, h] = _expert_head(x[chunk, h], ids[h, chunk], probs[h, chunk], gate_up[rows], down[rows], interleaved)
    return out


grouped_moe_interleaved = partial(grouped_moe, chunk_size=16384, interleaved=True)
