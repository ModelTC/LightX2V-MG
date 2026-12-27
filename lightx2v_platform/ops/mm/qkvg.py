# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.weak import WeakTensorKeyDictionary

_QKV_G_FUSED_CACHE = WeakTensorKeyDictionary()


def clear_weight_cache():
    _QKV_G_FUSED_CACHE.clear()


def qkvg_linear(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    g_weight: torch.Tensor,
) -> torch.Tensor:
    key = (
        qkv_weight.data_ptr(),
        getattr(qkv_weight, "_version", 0),
        g_weight.data_ptr(),
        getattr(g_weight, "_version", 0),
        qkv_weight.device,
    )
    cached = _QKV_G_FUSED_CACHE.get(qkv_weight)
    if cached is not None and cached[0] == key:
        w_fused = cached[1]
    else:
        w_fused = torch.cat((qkv_weight, g_weight), dim=0).contiguous()
        _QKV_G_FUSED_CACHE[qkv_weight] = (key, w_fused)
    return F.linear(x.to(w_fused.dtype), w_fused)


def qkvg_linear_fake(
    x: torch.Tensor,
    qkv_weight: torch.Tensor,
    g_weight: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], qkv_weight.shape[0] + g_weight.shape[0]), dtype=qkv_weight.dtype)
