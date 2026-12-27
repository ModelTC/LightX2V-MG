# SPDX-License-Identifier: Apache-2.0
import torch

from lightx2v_platform.ops.utils.backend import triton_platform


def get_unscaled_rms(x):
    if triton_platform(x.device) == "cuda":
        from .triton_ops import unscaled_rms

        return unscaled_rms


def apply_modality_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    num_modality: int,
    modality_ids: torch.Tensor | None = None,
    eps: float = 1e-6,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """FP32 RMSNorm supporting both single-modality and multi-modality stacked weights."""
    dtype = out_dtype or x.dtype
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    if num_modality == 1:
        return (xf * weight.float()).to(dtype)
    assert modality_ids is not None
    width = x.shape[-1]
    gathered = weight.float().view(num_modality, width).index_select(0, modality_ids)
    return (xf * gathered.reshape(-1, *(1,) * (x.dim() - 2), width)).to(dtype)
