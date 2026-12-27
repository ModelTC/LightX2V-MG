# SPDX-License-Identifier: Apache-2.0
from lightx2v_platform.ops.utils.backend import TRITON_PLATFORM, triton_platform

ROUTE_NORM_EPS = 1e-12


def get_grouped_moe(x, interleaved=False):
    platform = triton_platform(x.device)
    if platform == "cuda" and not interleaved:
        from . import hopper_grouped_moe as backend
    elif platform == "metax_cuda":
        from lightx2v_platform.ops.moe.metax_cuda import grouped_moe as backend
    elif platform == "cambricon_mlu":
        from lightx2v_platform.ops.moe.cambricon_mlu import grouped_moe as backend
    else:
        return None
    return backend.grouped_moe_interleaved if interleaved else backend.grouped_moe


def get_ranked_moe(x):
    if triton_platform(x.device) == "cuda":
        from .ranked_moe import ranked_moe

        return ranked_moe


def clear_moe_cache():
    if TRITON_PLATFORM == "cuda":
        from .ranked_moe import clear_gate_cache

        clear_gate_cache()
    elif TRITON_PLATFORM == "metax_cuda":
        from lightx2v_platform.ops.moe.metax_cuda.grouped_moe import clear_cache

        clear_cache()
