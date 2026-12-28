# SPDX-License-Identifier: Apache-2.0
"""BF16 projections over contiguous modality groups."""

import torch
import torch.nn.functional as F
import triton

from lightx2v.common.ops.swiglu7 import swiglu7_pair
from lightx2v.models.networks.magi2.kernels import _mhc_mix_output_kernel, _ulysses_out_a2a, _ulysses_packed_qkv_a2a
from lightx2v.models.networks.magi2.weights.common import grouped_linear


def swiglu7(x):
    return swiglu7_pair(*x.chunk(2, dim=-1)).to(x.dtype)


def unscaled_rms(x, eps=1e-6):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


def grouped_rms(x, norm, sizes, out_dtype=None):
    normed = unscaled_rms(x, norm.eps)
    dtype = out_dtype or x.dtype
    weight = norm.weight
    if weight.numel() == x.size(-1):
        return (normed * weight).to(dtype)
    out = torch.empty_like(normed, dtype=dtype)
    for rows, result, scale in zip(normed.split(sizes), out.split(sizes), weight.chunk(len(sizes))):
        result.copy_(rows * scale)
    return out


def mhc_pre(s, mhc, norm, sizes, iterations):
    n = s.shape[1]
    flat = unscaled_rms(s.flatten(1))
    weight = mhc.proj.tensor
    logits = F.linear(flat, weight) if mhc.num_modality == 1 else grouped_linear(flat, weight, sizes)
    pre, post, residual = (logits + mhc.bias.tensor).split((n, n, n * n), dim=-1)
    mix = residual.view(len(s), n, n).softmax(dim=-1) + 1e-12
    for _ in range(iterations):
        mix = mix / (mix.sum(-2, keepdim=True) + 1e-12)
        mix = mix / (mix.sum(-1, keepdim=True) + 1e-12)
    weights = pre.sigmoid().to(s.dtype)
    x = torch.einsum("tn,tnc->tc", weights.float(), s.float())
    return grouped_rms(x.to(s.dtype), norm, sizes), (2 * post.sigmoid()).to(s.dtype), mix.to(s.dtype)


def mhc_post(s, out, post, mix, fused):
    if fused:
        tokens, streams, width = s.shape
        result = torch.empty_like(s)
        _mhc_mix_output_kernel[(tokens, triton.cdiv(width, 512))](s, out, post.contiguous(), mix.contiguous(), result, width, streams, 512, enable_fp_fusion=False)
        return result
    spread = torch.einsum("tn,tc->tnc", post.float(), out.float())
    return (torch.bmm(mix.float(), s.float()) + spread).to(s.dtype)


def rotate(x, rope):
    sin, cos = rope[:, None].float().chunk(2, dim=-1)
    half = sin.size(-1)
    a, b, tail = x.split((half, half, x.size(-1) - 2 * half), dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin, tail), dim=-1).bfloat16()


def attention(backend, qkv, gate, attn, rope, order, sinks, valid, group, dim):
    kv = (qkv.size(-1) - gate.size(-1) * dim) // 2
    q, k, v = qkv.split((gate.size(-1) * dim, kv, kv), dim=-1)
    q = grouped_rms(q.unflatten(-1, (-1, dim)), attn.q_norm, order.sizes, torch.float32)
    k = grouped_rms(k.unflatten(-1, (-1, dim)), attn.k_norm, order.sizes, torch.float32)
    # Return to sequence order before RoPE and Ulysses, including padded rows.
    q = rotate(q[order.inv_perm], rope)
    k = rotate(k[order.inv_perm], rope)
    v = v.unflatten(-1, (-1, dim))[order.inv_perm]
    if group is not None:
        q, k, v = _ulysses_packed_qkv_a2a(q, k, v, group)
    out, lse = backend.apply_with_lse(q[:valid], k[:valid], v[:valid], softmax_scale=dim**-0.5)
    out = out.view(valid, q.shape[1], dim)
    # Round to BF16 before the sink correction and again before the output gate.
    out = (out.float() * torch.sigmoid(lse - sinks).unsqueeze(-1)).to(q.dtype)
    if valid < len(q):
        out = F.pad(out, (0, 0, 0, 0, 0, len(q) - valid))
    if group is not None:
        out = _ulysses_out_a2a(out, group)
    return (out[order.perm].float() * gate.sigmoid().unsqueeze(-1)).flatten(1).to(q.dtype)


def routed_experts(x, moe, arch, grouped_moe, chunk_size):
    heads, dim = x.shape[1:]
    router = moe.router_gate.tensor.view(heads, -1, dim)
    bias = moe.router_expert_bias.tensor.view(heads, 1, -1)
    scores = torch.einsum("shd,hed->hse", x.float(), router).sigmoid()
    ids = (scores + bias).topk(arch.moe_top_k, dim=-1).indices
    probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=1e-12)
    return grouped_moe(x, ids, probs * arch.moe_route_scale, moe.experts_w13.tensor, moe.experts_w2.tensor, chunk_size)
