# SPDX-License-Identifier: Apache-2.0
"""PyTorch implementations shared by the MAGI-2 custom op registrations."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.weak import WeakTensorKeyDictionary

_W_PHI_PAD_CACHE = WeakTensorKeyDictionary()
_QKV_G_FUSED_CACHE = WeakTensorKeyDictionary()


def clear_weight_cache():
    _QKV_G_FUSED_CACHE.clear()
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


def qknorm_rope_pack(
    qkv: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = qkv.shape[0]
    q, k, v = qkv.split([num_q * head_dim, num_kv * head_dim, num_kv * head_dim], dim=-1)
    q = q.view(tokens, num_q, head_dim).float()
    k = k.view(tokens, num_kv, head_dim).float()
    v = v.view(tokens, num_kv, head_dim)

    def _norm(x, w):
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        if num_modality == 1:
            return x * w.float()
        w2 = w.float().view(num_modality, head_dim).index_select(0, modality_ids)
        return x * w2.unsqueeze(1)

    q = _norm(q, q_norm_w)
    k = _norm(k, k_norm_w)
    sin, cos = rope.tensor_split(2, -1)
    rotary_dim = cos.shape[-1] * 2
    cos2 = cos.repeat(1, 2).unsqueeze(1)
    sin2 = sin.repeat(1, 2).unsqueeze(1)

    def _rope(x):
        r, p = x[..., :rotary_dim], x[..., rotary_dim:]
        f, s = r.chunk(2, dim=-1)
        out = r * cos2 + torch.cat((-s, f), dim=-1) * sin2
        return (torch.cat((out, p), dim=-1) if p.numel() else out).to(out_dtype)

    return _rope(q), _rope(k), v.to(out_dtype)
