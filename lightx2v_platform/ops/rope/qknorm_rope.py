# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch

from lightx2v_platform.ops.norm.rms_norm import apply_modality_rms_norm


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

    q = apply_modality_rms_norm(q, q_norm_w, num_modality=num_modality, modality_ids=modality_ids, eps=eps, out_dtype=torch.float32)
    k = apply_modality_rms_norm(k, k_norm_w, num_modality=num_modality, modality_ids=modality_ids, eps=eps, out_dtype=torch.float32)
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
