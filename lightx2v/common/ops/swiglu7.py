# SPDX-License-Identifier: Apache-2.0
import torch

from lightx2v_platform.ops.utils.backend import triton_platform

SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0


def get_swiglu7(x):
    platform = triton_platform(x.device)
    if platform == "cuda":
        from .triton_swiglu7 import swiglu7
    elif platform == "metax_cuda":
        from lightx2v_platform.ops.activation.metax_cuda.swiglu7 import swiglu7
    elif platform == "cambricon_mlu":
        from lightx2v_platform.ops.activation.cambricon_mlu.swiglu7 import swiglu7
    else:
        return None
    return swiglu7


def swiglu7_pair(gate, linear):
    gate = gate.float().clamp(max=SWIGLU7_LIMIT)
    return gate * torch.sigmoid(SWIGLU7_ALPHA * gate) * (linear.float().clamp(-SWIGLU7_LIMIT, SWIGLU7_LIMIT) + 1)
