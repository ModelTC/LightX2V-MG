# S5000 optimization contributions: SenseCore.
"""Opt-in TurboVAE eager helpers. Importing this module does not load Triton."""

import os

import torch


def enabled(x):
    return (
        os.environ.get("MAGI2_OPTIMIZED_TURBOVAE") == "1"
        and x.device.type == "musa"
        and x.dtype == torch.bfloat16
        and not torch.is_grad_enabled()
    )


def try_norm(x, eps=1e-8, act=0, pad=0):
    """Return fused C-axis norm/activation/padding, or None for the original path."""
    if (
        not enabled(x)
        or x.ndim != 5
        or not 0 < x.shape[1] <= 512
        or any(size == 0 for size in x.shape)
        or act not in (0, 1, 2)
        or pad not in (0, 1)
    ):
        return None
    from lightx2v.models.networks.magi2_s5000.ops.turbovae_kernels import fused_norm

    if not (x.is_contiguous() or x.is_contiguous(memory_format=torch.channels_last_3d)):
        x = x.contiguous()
    return fused_norm(x, eps=eps, act=act, out_last=True, pad=pad)


def norm_act_conv(x, norm, activation, conv):
    """Called only for TurboVAEDCausalConv3d, which replicates temporal endpoints."""
    act = (
        1
        if type(activation) is torch.nn.SiLU
        else 2 if type(activation) is torch.nn.ReLU else None
    )
    if (
        not norm.training
        and norm.weight is None
        and act is not None
        and conv.kernel_size[0] in (1, 3)
    ):
        y = try_norm(x, norm.eps, act, (conv.kernel_size[0] - 1) // 2)
        if y is not None:
            return conv.conv(y)
    return conv(activation(norm(x)))


def try_upsample(x, scale_factor, mode):
    if (
        not enabled(x)
        or x.ndim != 4
        or any(size == 0 for size in x.shape)
        or scale_factor != (2.0, 2.0)
        or mode != "nearest-exact"
    ):
        return None
    from lightx2v.models.networks.magi2_s5000.ops.turbovae_kernels import upsample2x

    return upsample2x(x)


def prepare_weights(model):
    """Prepare convolution strides once after loading, before framework offload setup."""
    if os.environ.get("MAGI2_OPTIMIZED_TURBOVAE") != "1":
        return
    for module in model.modules():
        if not isinstance(module, (torch.nn.Conv3d, torch.nn.Conv2d)):
            continue
        weight = module.weight
        if (
            module.training
            or weight.device.type != "musa"
            or weight.dtype != torch.bfloat16
        ):
            continue
        fmt = (
            torch.channels_last_3d
            if isinstance(module, torch.nn.Conv3d)
            else torch.channels_last
        )
        # clone forces unambiguous strides even for 1x1x1 convolution weights.
        module.weight.data = weight.data.clone(memory_format=fmt)


def try_temporal_upsample(x, is_first_chunk, scale_factor, mode):
    """Fuse channel-to-time unpacking and spatial 2x nearest copying."""
    if (
        not enabled(x)
        or x.ndim != 5
        or any(size == 0 for size in x.shape)
        or x.shape[1] % 2 != 0
        or scale_factor != (2.0, 2.0)
        or mode != "nearest-exact"
    ):
        return None
    from lightx2v.models.networks.magi2_s5000.ops.turbovae_kernels import temporal_upsample2x

    return temporal_upsample2x(x, is_first_chunk)
