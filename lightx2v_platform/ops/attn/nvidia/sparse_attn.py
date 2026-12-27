# SPDX-License-Identifier: Apache-2.0
import torch

try:
    from flash_attn_interface import flash_attn_func as _fa3_func
except ImportError:
    _fa3_func = None

try:
    from magi_attention.api import flex_flash_attn_func as _magi_flex_flash_attn_func
except ImportError:
    _magi_flex_flash_attn_func = None


def sink_attention(q, k, v, sinks_local, used_tokens, softmax_scale):
    if _fa3_func is None or torch.cuda.get_device_capability(q.device)[0] != 9:
        return None
    total_tokens, num_heads, head_dim = q.shape
    used = used_tokens if 0 < used_tokens <= total_tokens else total_tokens
    if used <= 0:
        return q.new_zeros(total_tokens, num_heads, head_dim)
    out_raw, lse, *_ = _fa3_func(
        q[None, :used],
        k[None, :used],
        v[None, :used],
        softmax_scale=softmax_scale,
        causal=False,
        return_attn_probs=True,
    )
    out_raw = out_raw[0]
    if sinks_local is not None:
        # A virtual key with logit sink and zero value scales the live attention.
        lse_t = lse[0].transpose(0, 1)
        scale = torch.sigmoid(lse_t.float() - sinks_local.float().unsqueeze(0)).unsqueeze(-1)
        out_raw = (out_raw.float() * scale).to(q.dtype)
    if used < total_tokens:
        full = q.new_zeros(total_tokens, num_heads, head_dim)
        full[:used] = out_raw
        return full
    return out_raw


def block_attention(q, k, v, q_ranges, k_ranges, softmax_scale):
    if _magi_flex_flash_attn_func is None or torch.cuda.get_device_capability(q.device)[0] < 9:
        return None
    out, _ = _magi_flex_flash_attn_func(
        q,
        k,
        v,
        q_ranges,
        k_ranges,
        softmax_scale=softmax_scale,
        deterministic=True,
        disable_fwd_atomic_reduction=True,
        auto_range_merge=True,
    )
    return out
