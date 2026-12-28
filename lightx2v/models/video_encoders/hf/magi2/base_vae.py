# SPDX-License-Identifier: Apache-2.0
"""FP32 Wan encoding and windowed Turbo decoding for MAGI-2."""

import os

import torch

from lightx2v.models.video_encoders.hf.wan.vae import RMS_norm as ChannelNorm
from lightx2v.models.video_encoders.hf.wan.vae_2_2 import RMS_norm

from .turbo_vae import _load_wan_vae


def video_pixels(video):
    """Convert [1, 3, T, H, W] to host THWC, truncating as in MAGI-2."""
    chunks = []
    for chunk in video[0].split(16, dim=1):
        values = (chunk.float() * 0.5 + 0.5).clamp_(0, 1).mul_(255)
        chunks.append(values.permute(1, 2, 3, 0).to(torch.uint8).cpu())
    return torch.cat(chunks)


def load_base_wan_vae(vae_path, device, cpu_offload):
    # Magi2Conditions moves only the active stage, once per request.
    target = torch.device("cpu") if cpu_offload else device
    vae = _load_wan_vae(os.fspath(vae_path), target, cpu_offload=False, dtype=torch.float32)
    vae.scale = [tensor.to(device) for tensor in vae.scale]
    # MAGI-2 uses Wan's L2 channel normalization instead of the Wan2.2 mean-square epsilon.
    for name, layer in list(vae.model.named_modules()):
        if isinstance(layer, RMS_norm):
            norm = ChannelNorm(layer.gamma.size(0), images=layer.gamma.ndim == 3)
            norm.gamma = layer.gamma
            vae.model.set_submodule(name, norm.eval())
    return vae


def decode_turbo(vae, video):
    # Round the latent before applying Wan's inverse standard deviation.
    z = video[None].bfloat16() / vae.latents_std.reciprocal() + vae.latents_mean
    z, _ = vae._pad_to_window_grid(z.bfloat16())
    frames = []
    for start, stop, first, left, right in vae._window_specs(z.size(2)):
        output = vae.decoder(z[:, :, start:stop], is_first_chunk=first)
        frames.append(video_pixels(output[:, :, left:right]))
    count = 1 + (video.size(1) - 1) * vae.temporal_compression_ratio
    return torch.cat(frames)[:count]
