"""Dispatch RMSNorm without importing optional accelerators on other platforms."""

import torch


def rms_norm(x, weight, eps):
    if torch.version.hip:
        if weight is not None:
            try:
                from aiter import rms_norm as aiter_rms_norm
            except ImportError:
                pass
            else:
                flat = x.reshape(-1, x.shape[-1]).contiguous()
                return aiter_rms_norm(flat, weight, eps).view(x.shape)
        return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight=weight, eps=eps)

    from lightx2v_kernel.nvidia.triton import rms_norm as triton_rms_norm

    return triton_rms_norm(x, weight, eps)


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
