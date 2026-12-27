# SPDX-License-Identifier: Apache-2.0
import torch
from loguru import logger

from lightx2v_platform.base.global_var import AI_DEVICE, PLATFORM
from lightx2v_platform.ops.utils.backend import TRITON_PLATFORM, triton_platform

_flash = None
if PLATFORM == "cuda":
    try:
        from flash_attn import flash_attn_func as _flash
    except ImportError as error:
        logger.warning(f"FlashAttention 2 is unavailable: {error}")
elif PLATFORM == "metax_cuda":
    from .metax_cuda.metax_flash_attn import flash_attn_func as _flash


def flash_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, with_lse=False):
    """Sequence-major attention for one clip, optionally returning per-head log-sum-exp."""
    if q.device.type != AI_DEVICE:
        return None
    if TRITON_PLATFORM == "cambricon_mlu":
        from .cambricon_mlu.flash_attn import flash_attention as mlu_flash

        return mlu_flash(q, k, v, with_lse=with_lse)
    if _flash is None:
        return None
    if with_lse:
        out, lse, _ = _flash(q[None], k[None], v[None], softmax_scale=q.size(-1) ** -0.5, return_attn_probs=True)
        return out[0], lse[0].T
    return _flash(q[None], k[None], v[None])[0]


def get_sparse_attention(q):
    platform = triton_platform(q.device)
    if platform == "cuda":
        from .nvidia import sparse_attn
    elif platform == "cambricon_mlu":
        from .cambricon_mlu import sparse_attn
    else:
        return None
    return sparse_attn


def clear_attention_cache():
    if TRITON_PLATFORM == "cambricon_mlu":
        from .cambricon_mlu.sparse_attn import clear_cache

        clear_cache()
