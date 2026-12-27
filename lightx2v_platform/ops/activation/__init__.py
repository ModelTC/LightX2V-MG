# SPDX-License-Identifier: Apache-2.0
from lightx2v_platform.ops.utils.backend import triton_platform

SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0


def get_swiglu7(x):
    platform = triton_platform(x.device)
    if platform == "cuda":
        from .nvidia.swiglu7 import swiglu7
    elif platform == "metax_cuda":
        from .metax_cuda.swiglu7 import swiglu7
    elif platform == "cambricon_mlu":
        from .cambricon_mlu.swiglu7 import swiglu7
    else:
        return None
    return swiglu7
