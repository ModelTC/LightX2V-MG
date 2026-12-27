# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
from torch.utils.weak import WeakTensorKeyDictionary

from lightx2v_platform.ops.utils.backend import triton_platform

_W_PHI_PAD_CACHE = WeakTensorKeyDictionary()


def clear_weight_cache():
    _W_PHI_PAD_CACHE.clear()


def mhc_pre_norm_fake(streams: torch.Tensor, *args, **kwargs):
    tokens, num_stream, hidden = streams.shape
    return (
        streams.new_empty((tokens, hidden)),
        streams.new_empty((tokens, num_stream), dtype=torch.float32),
        streams.new_empty((tokens, num_stream, num_stream), dtype=torch.float32),
    )


def get_mhc_w_phi_pad(norm_weight: torch.Tensor, phi_fused: torch.Tensor, num_modality: int) -> torch.Tensor:
    k_dim, n_cols = phi_fused.shape
    key = (
        norm_weight.data_ptr(),
        getattr(norm_weight, "_version", 0),
        phi_fused.data_ptr(),
        getattr(phi_fused, "_version", 0),
        num_modality,
        phi_fused.device,
    )
    cached = _W_PHI_PAD_CACHE.get(phi_fused)
    if cached is not None and cached[0] == key:
        return cached[1]
    w_pad = torch.zeros((num_modality, k_dim, 32), dtype=torch.bfloat16, device=phi_fused.device)
    nw = norm_weight.float().view(num_modality, k_dim)
    phi_f = phi_fused.float()
    w_pad[:, :, :n_cols].copy_((nw.unsqueeze(-1) * phi_f.unsqueeze(0)).bfloat16())
    _W_PHI_PAD_CACHE[phi_fused] = (key, w_pad)
    return w_pad


def get_mhc(x):
    if triton_platform(x.device) == "cuda":
        from . import triton_mhc

        return triton_mhc
