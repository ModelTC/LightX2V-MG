"""MAGI-2 custom ops and device-independent SP/EP scheduling."""

from __future__ import annotations

import sys
from collections.abc import Sequence

import torch
import torch.distributed as dist
import torch.nn.functional as F

from lightx2v_platform.ops.a2a import get_ulysses_qkv
from lightx2v_platform.ops.activation import get_swiglu7, swiglu7_pair
from lightx2v_platform.ops.attn import torch_attention
from lightx2v_platform.ops.attn.flash_attention import clear_attention_cache, flash_attention, get_sparse_attention
from lightx2v_platform.ops.mm import qkvg
from lightx2v_platform.ops.moe.routed import ROUTE_NORM_EPS, clear_moe_cache, get_grouped_moe, get_ranked_moe
from lightx2v_platform.ops.norm import get_mhc, get_unscaled_rms, mhc
from lightx2v_platform.ops.norm.rms_norm import apply_modality_rms_norm
from lightx2v_platform.ops.rope.qknorm_rope import qknorm_rope_pack
from lightx2v_platform.ops.utils.staging import clear_staging_buffers, staging_buffer

from .packing import _get_process_group, cached_modality_runs, clear_modality_cache


def clear_magi2_runtime_caches() -> None:
    """Release cached staging buffers, fused weight copies, and tensor metadata caches."""
    cuda_ops = sys.modules.get(f"{__package__}.kernels")
    if cuda_ops is not None:
        cuda_ops.clear_magi2_runtime_caches()
    clear_staging_buffers()
    clear_moe_cache()
    clear_attention_cache()
    mhc.clear_weight_cache()
    qkvg.clear_weight_cache()
    clear_modality_cache()


def _swiglu7_torch(x):
    return swiglu7_pair(x[..., ::2], x[..., 1::2]).to(x.dtype)


@torch.library.custom_op("lightx2v_magi2::swiglu7_interleaved", mutates_args=())
def magi2_swiglu7_interleaved_op(x: torch.Tensor) -> torch.Tensor:
    op = get_swiglu7(x)
    if op is not None and x.numel():
        return op(x)
    return _swiglu7_torch(x)


@magi2_swiglu7_interleaved_op.register_fake
def _magi2_swiglu7_interleaved_fake(x: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], x.shape[-1] // 2))


swiglu7_interleaved = magi2_swiglu7_interleaved_op


@torch.library.custom_op("lightx2v::magi2_modality_linear", mutates_args=())
def magi2_modality_linear_op(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    modality_ids: torch.Tensor,
) -> torch.Tensor:
    w0 = weights[0]
    if x.dtype != w0.dtype:
        x = x.to(w0.dtype)
    if len(weights) == 1:
        return torch.mm(x, w0)
    runs = cached_modality_runs(modality_ids)
    if len(runs) == 1:
        # Single-modality SP rank (e.g. ranks 0..6 in 10s SP8): zero-copy single GEMM.
        return torch.mm(x, weights[runs[0][2]])
    out = x.new_empty((*x.shape[:-1], w0.shape[1]))
    for start, count, modality in runs:
        torch.mm(x.narrow(0, start, count), weights[modality], out=out.narrow(0, start, count))
    return out


@magi2_modality_linear_op.register_fake
def _magi2_modality_linear_fake(
    x: torch.Tensor,
    weights: Sequence[torch.Tensor],
    modality_ids: torch.Tensor,
) -> torch.Tensor:
    w0 = weights[0]
    return x.new_empty((*x.shape[:-1], w0.shape[1]), dtype=w0.dtype)


def _mh_moe_torch_fallback(
    tokens: torch.Tensor,
    gate: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    num_heads: int,
    num_experts: int,
) -> torch.Tensor:
    num_tokens, _, head_dim = tokens.shape
    per_head = tokens.float().transpose(0, 1)
    gate_t = gate.view(num_heads, num_experts, head_dim).transpose(1, 2).float()
    logits = torch.bmm(per_head, gate_t)
    scores = F.softmax(logits, dim=-1) if score_func == "softmax" else logits.sigmoid()
    biased = scores + expert_bias.view(num_heads, 1, num_experts)
    topk_ids = torch.topk(biased, k=top_k, dim=-1, sorted=False)[1]
    topk_weights = scores.gather(-1, topk_ids)
    if route_norm and top_k > 1:
        topk_weights = F.normalize(topk_weights, p=1, dim=-1, eps=ROUTE_NORM_EPS)
    topk_weights = topk_weights * route_scale
    op = get_grouped_moe(tokens, interleaved=True)
    if op is not None:
        return op(tokens, topk_ids, topk_weights, w13, w2)

    out = torch.zeros((num_heads, num_tokens, head_dim), dtype=torch.float32, device=tokens.device)
    for h in range(num_heads):
        h_tok = tokens[:, h, :]
        h_ids = topk_ids[h]
        h_w = topk_weights[h]
        w13_h = w13[h * num_experts : (h + 1) * num_experts]
        w2_h = w2[h * num_experts : (h + 1) * num_experts]
        flat_ids = h_ids.reshape(-1)
        order = torch.argsort(flat_ids, stable=True)
        sorted_ids = flat_ids[order]
        counts = torch.bincount(sorted_ids, minlength=num_experts).tolist()
        tok_idx = order // top_k
        gathered = h_tok.index_select(0, tok_idx).bfloat16()
        splits = torch.split(gathered, counts, dim=0)
        res_chunks = []
        for e_idx, chunk in enumerate(splits):
            if chunk.shape[0] == 0:
                res_chunks.append(chunk)
                continue
            act = _swiglu7_torch(F.linear(chunk, w13_h[e_idx].bfloat16()))
            res_chunks.append(F.linear(act, w2_h[e_idx].bfloat16()))
        y_sorted = torch.cat(res_chunks, dim=0)
        y_orig = torch.empty_like(y_sorted)
        y_orig[order] = y_sorted
        y_orig = y_orig.view(num_tokens, top_k, head_dim).float() * h_w.unsqueeze(-1)
        out[h] = y_orig.sum(dim=1)
    return out.transpose(0, 1).to(tokens.dtype)


@torch.library.custom_op("lightx2v_magi2::ep_moe_overlapped", mutates_args=())
def magi2_ep_moe_overlapped_op(
    h_norm: torch.Tensor,
    moe_in: torch.Tensor,
    modality_ids: torch.Tensor,
    gate_fp32: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    merge_weight: torch.Tensor,
    shared_fc1_weight: torch.Tensor,
    shared_fc2_weight: torch.Tensor,
    mod_fc1_weights: Sequence[torch.Tensor],
    mod_fc2_weights: Sequence[torch.Tensor],
    num_heads: int,
    local_num_heads: int,
    num_experts: int,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    ep_group_key: int,
    overlap_ep: bool,
) -> torch.Tensor:
    ep_group = _get_process_group(ep_group_key)
    ep_size = 1 if ep_group is None else dist.get_world_size(ep_group)
    num_tokens = h_norm.shape[0]
    moe_hidden = moe_in.shape[1]
    head_dim = moe_hidden // num_heads

    if ep_size > 1:
        shape = (ep_size, num_tokens, local_num_heads, head_dim)
        send = staging_buffer(("ep_send", ep_group_key), shape, moe_in.dtype, moe_in.device)
        recv = staging_buffer(("ep_recv", ep_group_key), shape, moe_in.dtype, moe_in.device)
        send.copy_(moe_in.view(num_tokens, ep_size, local_num_heads, head_dim).transpose(0, 1))
        dispatch = dist.all_to_all_single(recv, send, group=ep_group, async_op=overlap_ep)
        owned = recv.view(-1, local_num_heads, head_dim)
    else:
        owned = moe_in.view(num_tokens, local_num_heads, head_dim)

    # The two shared experts overlap dispatch and the return transfer, respectively.
    agnostic = torch.mm(swiglu7_interleaved(torch.mm(h_norm.to(shared_fc1_weight.dtype), shared_fc1_weight)), shared_fc2_weight)
    if ep_size > 1 and overlap_ep:
        dispatch.wait()

    op = get_ranked_moe(owned)
    args = (owned, gate_fp32, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func)
    moe_out = op(*args) if op is not None else None
    if moe_out is None:
        moe_out = _mh_moe_torch_fallback(*args, local_num_heads, num_experts)

    if ep_size > 1:
        returned = staging_buffer(("ep_urecv", ep_group_key), shape, moe_out.dtype, moe_out.device)
        combine = dist.all_to_all_single(returned, moe_out.contiguous().view(shape), group=ep_group, async_op=overlap_ep)
    per_mod = magi2_modality_linear_op(
        swiglu7_interleaved(magi2_modality_linear_op(h_norm, mod_fc1_weights, modality_ids)),
        mod_fc2_weights,
        modality_ids,
    )
    if ep_size > 1:
        if overlap_ep:
            combine.wait()
        moe_out = returned.transpose(0, 1)
    routed = torch.mm(moe_out.reshape(num_tokens, moe_hidden).to(merge_weight.dtype), merge_weight)
    return routed + agnostic + per_mod


@magi2_ep_moe_overlapped_op.register_fake
def _magi2_ep_moe_overlapped_fake(
    h_norm: torch.Tensor,
    moe_in: torch.Tensor,
    modality_ids: torch.Tensor,
    gate_fp32: torch.Tensor,
    expert_bias: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    merge_weight: torch.Tensor,
    shared_fc1_weight: torch.Tensor,
    shared_fc2_weight: torch.Tensor,
    mod_fc1_weights: Sequence[torch.Tensor],
    mod_fc2_weights: Sequence[torch.Tensor],
    num_heads: int,
    local_num_heads: int,
    num_experts: int,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    ep_group_key: int,
    overlap_ep: bool,
) -> torch.Tensor:
    return torch.empty_like(h_norm)


@torch.library.custom_op("lightx2v_magi2::mhc_pre_norm_fused", mutates_args=())
def magi2_mhc_pre_norm_fused_op(
    streams: torch.Tensor,
    mhc_norm_weight: torch.Tensor,
    phi_fused: torch.Tensor,
    alpha_pre: torch.Tensor,
    bias_pre: torch.Tensor,
    matmul_scale: float,
    mhc_eps: float,
    out_norm_weight: torch.Tensor,
    out_norm_eps: float,
    modality_ids: torch.Tensor,
    mhc_num_modality: int,
    out_num_modality: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens, num_stream, hidden = streams.shape
    k_dim = num_stream * hidden
    w_phi_pad = mhc.get_mhc_w_phi_pad(mhc_norm_weight, phi_fused, mhc_num_modality)
    runs = ((0, tokens, 0),) if mhc_num_modality == 1 else cached_modality_runs(modality_ids)
    backend = get_mhc(streams)
    if backend is not None:
        result = backend.mhc_pre_norm(streams, w_phi_pad, alpha_pre, bias_pre, matmul_scale, mhc_eps, out_norm_weight, out_norm_eps, modality_ids, runs, out_num_modality)
        if result is not None:
            return result

    flat = streams.reshape(tokens, k_dim).float()
    rms = flat * torch.rsqrt(flat.pow(2).mean(-1, keepdim=True) + mhc_eps)
    n_cols = phi_fused.shape[1]
    w_f = w_phi_pad[:, :, :n_cols].float()
    if mhc_num_modality == 1:
        fused = torch.matmul(rms, w_f[0])
    else:
        fused = torch.empty((tokens, n_cols), dtype=torch.float32, device=streams.device)
        for start, count, mod in runs:
            fused[start : start + count] = torch.matmul(rms[start : start + count], w_f[mod])
    h_pre, h_post, h_res = torch.split(fused, [num_stream, num_stream, num_stream * num_stream], dim=-1)
    gate = torch.sigmoid(alpha_pre.float() * matmul_scale * h_pre + bias_pre.float())
    x_in = torch.einsum("tn,tnc->tc", gate.to(streams.dtype), streams)
    x_norm = apply_modality_rms_norm(x_in, out_norm_weight, num_modality=out_num_modality, modality_ids=modality_ids, eps=out_norm_eps, out_dtype=streams.dtype)
    # Custom op outputs cannot alias two views of the same projection.
    return x_norm, h_post.clone(), h_res.contiguous().view(tokens, num_stream, num_stream)


magi2_mhc_pre_norm_fused_op.register_fake(mhc.mhc_pre_norm_fake)


@torch.library.custom_op("lightx2v_magi2::mhc_sinkhorn_mix_output", mutates_args=())
def magi2_mhc_sinkhorn_mix_output_op(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    matmul_scale: float,
    sinkhorn_iters: int,
    eps: float,
) -> torch.Tensor:
    tokens, num_stream, hidden = streams.shape
    backend = get_mhc(streams)
    if backend is not None:
        result = backend.mhc_mix_output(streams, block_out, h_post, h_res, alpha_post, bias_post, alpha_res, bias_res, matmul_scale, sinkhorn_iters, eps)
        if result is not None:
            return result
    post = 2.0 * torch.sigmoid(alpha_post * matmul_scale * h_post + bias_post)
    h = alpha_res * matmul_scale * h_res.float() + bias_res
    m = torch.exp(h - h.amax(dim=(-2, -1), keepdim=True))
    for _ in range(sinkhorn_iters):
        m = m / (m.sum(dim=-2, keepdim=True) + eps)
        m = m / (m.sum(dim=-1, keepdim=True) + eps)
    mixed = torch.bmm(m, streams.float())
    return mixed.addcmul_(post.unsqueeze(-1), block_out.float().unsqueeze(1)).to(streams.dtype)


@magi2_mhc_sinkhorn_mix_output_op.register_fake
def _magi2_mhc_sinkhorn_mix_output_fake(
    streams: torch.Tensor,
    block_out: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    alpha_post: torch.Tensor,
    bias_post: torch.Tensor,
    alpha_res: torch.Tensor,
    bias_res: torch.Tensor,
    matmul_scale: float,
    sinkhorn_iters: int,
    eps: float,
) -> torch.Tensor:
    return torch.empty_like(streams)


magi2_qkvg_linear_op = torch.library.custom_op("lightx2v_magi2::qkvg_linear", qkvg.qkvg_linear, mutates_args=())
magi2_qkvg_linear_op.register_fake(qkvg.qkvg_linear_fake)


def _fused_qknorm_rope_sp_prep(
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
    sp_group: dist.ProcessGroup | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sp_size = 1 if sp_group is None else dist.get_world_size(sp_group)
    seq_local = qkv.shape[0]
    local_q, local_kv = num_q // sp_size, num_kv // sp_size
    shape = (sp_size, seq_local, local_q + 2 * local_kv, head_dim)
    ulysses = get_ulysses_qkv(qkv)
    if ulysses is not None or sp_size > 1:
        send = staging_buffer(("qkv_send", id(sp_group)), shape, qkv.dtype, qkv.device)
    packed = ulysses is not None and ulysses.pack_qkv(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, send)
    if not packed:
        q, k, v = qknorm_rope_pack(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, qkv.dtype)
        if sp_size == 1:
            return q, k, v
        for part, target in zip((q, k, v), send.split((local_q, local_kv, local_kv), dim=2)):
            target.copy_(part.view(seq_local, sp_size, -1, head_dim).transpose(0, 1))

    recv = send
    if sp_size > 1:
        recv = staging_buffer(("qkv_recv", id(sp_group)), shape, qkv.dtype, qkv.device)
        dist.all_to_all_single(recv, send, group=sp_group)
    if packed:
        return ulysses.unpack_qkv(recv, local_q, local_kv)
    return tuple(part.contiguous() for part in recv.flatten(0, 1).split((local_q, local_kv, local_kv), dim=1))


def _fused_sp_out_gate(
    out: torch.Tensor,
    gate: torch.Tensor,
    sp_group: dist.ProcessGroup | None,
) -> torch.Tensor:
    seq_full, local_h, head_dim = out.shape
    sp_size = 1 if sp_group is None else dist.get_world_size(sp_group)
    seq_local = seq_full // sp_size
    recv = out.view(sp_size, seq_local, local_h, head_dim).contiguous()
    if sp_size > 1:
        send = recv
        recv = staging_buffer(("o_recv", id(sp_group)), send.shape, out.dtype, out.device)
        dist.all_to_all_single(recv, send, group=sp_group)
    ulysses = get_ulysses_qkv(out)
    if ulysses is not None and head_dim == 128:
        return ulysses.out_gate(recv, gate)
    local = recv.transpose(0, 1).reshape(seq_local, sp_size * local_h, head_dim)
    return (local.float() * torch.sigmoid(gate.float()).unsqueeze(-1)).flatten(1).to(out.dtype)


@torch.library.custom_op("lightx2v_magi2::fa3_sink_attn_qkv", mutates_args=())
def magi2_sink_attn_qkv_op(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    sinks_local: torch.Tensor,
    used_tokens: int,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    softmax_scale: float,
    sp_group_key: int,
) -> torch.Tensor:
    sp_group = _get_process_group(sp_group_key)
    q, k, v = _fused_qknorm_rope_sp_prep(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, sp_group)
    sinks_arg = sinks_local if sinks_local.numel() > 0 else None
    attn = get_sparse_attention(q)
    args = (q, k, v, sinks_arg, used_tokens, softmax_scale)
    out = attn.sink_attention(*args) if attn is not None else None
    if out is None:
        out = torch_attention.sink_attention(*args)
    return _fused_sp_out_gate(out, gate, sp_group)


@magi2_sink_attn_qkv_op.register_fake
def _magi2_fa3_sink_attn_qkv_fake(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    sinks_local: torch.Tensor,
    used_tokens: int,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    softmax_scale: float,
    sp_group_key: int,
) -> torch.Tensor:
    return qkv.new_empty((qkv.shape[0], num_q * head_dim))


@torch.library.custom_op("lightx2v_magi2::ffa_block_attn_qkv", mutates_args=())
def magi2_ffa_block_attn_qkv_op(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    softmax_scale: float,
    sp_group_key: int,
) -> torch.Tensor:
    sp_group = _get_process_group(sp_group_key)
    q, k, v = _fused_qknorm_rope_sp_prep(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, sp_group)
    attn = get_sparse_attention(q)
    args = (q, k, v, q_ranges, k_ranges, softmax_scale)
    out = attn.block_attention(*args) if attn is not None else None
    if out is None:
        out = torch_attention.block_attention(*args)
    return _fused_sp_out_gate(out, gate, sp_group)


@magi2_ffa_block_attn_qkv_op.register_fake
def _magi2_ffa_block_attn_qkv_fake(
    qkv: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    rope: torch.Tensor,
    modality_ids: torch.Tensor,
    q_ranges: torch.Tensor,
    k_ranges: torch.Tensor,
    num_modality: int,
    num_q: int,
    num_kv: int,
    head_dim: int,
    eps: float,
    softmax_scale: float,
    sp_group_key: int,
) -> torch.Tensor:
    return qkv.new_empty((qkv.shape[0], num_q * head_dim))


def _exchange(send, group):
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    return recv


def _to_heads(x, group):
    if group is None:
        return x
    rows, heads, dim = x.shape
    size = dist.get_world_size(group)
    send = x.view(rows, size, heads // size, dim).transpose(0, 1).contiguous()
    return _exchange(send, group).flatten(0, 1)


def _to_rows(x, group):
    if group is None:
        return x
    size = dist.get_world_size(group)
    send = x.unflatten(0, (size, -1)).contiguous()
    return _exchange(send, group).transpose(0, 1).flatten(1, 2)


@torch.library.custom_op("lightx2v_magi2::sink_attention", mutates_args=())
def sink_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, sinks: torch.Tensor, valid: int, group_key: int) -> torch.Tensor:
    group = _get_process_group(group_key)
    q, k, v = (_to_heads(t, group) for t in (q, k, v))
    live = q[:valid], k[:valid], v[:valid]
    result = flash_attention(*live, with_lse=True)
    out, lse = torch_attention.attention_with_lse(*live) if result is None else result
    # The published model applies sinks after rounding the attention output to BF16.
    weight = torch.sigmoid(lse - sinks)
    scaled = (out.float() * weight.unsqueeze(-1)).to(q.dtype)
    if valid < q.size(0):
        scaled = F.pad(scaled, (0, 0, 0, 0, 0, q.size(0) - valid))
    return _to_rows(scaled, group)


@sink_attention.register_fake
def _sink_attention_fake(q, k, v, sinks, valid, group_key):
    return torch.empty_like(q, memory_format=torch.contiguous_format)


def _route(x, router, bias, top_k, scale):
    heads, dim = x.shape[1:]
    logits = torch.einsum("shd,hed->hse", x.float(), router.view(heads, -1, dim))
    scores = logits.sigmoid()
    ids = (scores + bias.view(heads, 1, -1)).topk(top_k, dim=-1).indices
    probs = F.normalize(scores.gather(-1, ids), p=1, dim=-1, eps=ROUTE_NORM_EPS)
    return probs * scale, ids


@torch.library.custom_op("lightx2v_magi2::routed_experts", mutates_args=())
def routed_experts(
    x: torch.Tensor, router: torch.Tensor, bias: torch.Tensor, gate_up: torch.Tensor, down: torch.Tensor, top_k: int, scale: float, group_key: int, backend: str = "torch", chunk_size: int = 0
) -> torch.Tensor:
    group = _get_process_group(group_key)
    x = _to_heads(x, group)
    probs, ids = _route(x, router, bias, top_k, scale)
    if backend == "grouped":
        grouped_moe = get_grouped_moe(x)
        if grouped_moe is None:
            raise RuntimeError(f"Grouped MAGI-2 experts are unavailable on {x.device}")
        return _to_rows(grouped_moe(x, ids, probs, gate_up, down, chunk_size), group)
    experts = gate_up.size(0) // x.size(1)
    out = torch.zeros_like(x, dtype=torch.float32)
    for head in range(x.size(1)):
        flat = ids[head].flatten()
        order = flat.argsort(stable=True)
        rows = order // top_k
        weights = probs[head].flatten()[order]
        packed = x[:, head].index_select(0, rows)
        counts = torch.bincount(flat, minlength=experts).tolist()
        for i, chunk in enumerate(packed.split(counts)):
            if not chunk.numel():
                continue
            expert = head * experts + i
            gate, up = gate_up[expert].chunk(2)
            hidden = swiglu7_pair(F.linear(chunk, gate), F.linear(chunk, up)).to(x.dtype)
            chunk.copy_(F.linear(hidden, down[expert]))
        # Accumulate each token's experts in ascending order. Atomic index_add_ changes BF16 rounding between runs.
        slots = rows.argsort(stable=True).view(-1, top_k)
        for idx in slots.unbind(1):
            out[:, head].add_(packed.index_select(0, idx).float() * weights[idx, None])
    return _to_rows(out.to(x.dtype), group)


@routed_experts.register_fake
def _routed_experts_fake(x, router, bias, gate_up, down, top_k, scale, group_key, backend="torch", chunk_size=0):
    return torch.empty_like(x)


@torch.library.custom_op("lightx2v_magi2::expert_sum", mutates_args=())
def expert_sum(routed: torch.Tensor, shared: torch.Tensor, specific: torch.Tensor) -> torch.Tensor:
    # Round shared + specific to BF16 before adding the routed expert.
    return routed + (shared + specific)


@expert_sum.register_fake
def _expert_sum_fake(routed, shared, specific):
    return torch.empty_like(routed)


def unscaled_rms(x, eps=1e-6, *, fused=False):
    op = get_unscaled_rms(x) if fused else None
    if op is not None:
        return op(x, eps)
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)


@torch.library.custom_op("lightx2v_magi2::round_bf16", mutates_args=())
def _round_bf16(x: torch.Tensor) -> torch.Tensor:
    return x.bfloat16()


@_round_bf16.register_fake
def _round_bf16_fake(x):
    return torch.empty_like(x, dtype=torch.bfloat16)


def _stream_cast(x, dtype):
    # Inductor can elide a BF16 round trip before the next FP32 projection or reduction.
    if torch.compiler.is_compiling() and dtype == torch.bfloat16:
        return _round_bf16(x)
    return x.to(dtype)


def grouped_linear(x, weights, sizes, num_modality):
    if num_modality == 1:
        return F.linear(x, weights)
    out = x.new_empty(len(x), weights.shape[0] // num_modality)
    for rows, result, weight in zip(x.split(sizes), out.split(sizes), weights.chunk(num_modality)):
        if len(rows):
            torch.mm(rows, weight.t(), out=result)
    return out


def grouped_rms(x, norm, sizes, out_dtype=None):
    normed = unscaled_rms(x, norm.eps)
    dtype = out_dtype or x.dtype
    weight = norm.weight
    if weight.numel() == x.size(-1):
        return _stream_cast(normed * weight, dtype)
    out = torch.empty_like(normed, dtype=normed.dtype if torch.compiler.is_compiling() else dtype)
    for rows, result, scale in zip(normed.split(sizes), out.split(sizes), weight.chunk(len(sizes))):
        result.copy_(rows * scale)
    return _stream_cast(out, dtype)


def swiglu7(x, fused=False):
    op = get_swiglu7(x) if fused else None
    if op is not None:
        return op(x, interleaved=False)
    return swiglu7_pair(*x.chunk(2, dim=-1))


def grouped_mhc_pre(s, mhc_w, norm, sizes, fused, iterations):
    n = s.shape[1]
    flat = unscaled_rms(s.flatten(1), fused=fused)
    logits = grouped_linear(flat, mhc_w.proj.tensor, sizes, mhc_w.num_modality) + mhc_w.bias.tensor
    pre, post, residual = logits.split((n, n, n * n), dim=-1)
    mix = residual.view(len(s), n, n).softmax(dim=-1) + 1e-12
    weights = _stream_cast(pre.sigmoid(), s.dtype)
    backend = get_mhc(s) if fused else None
    if backend is not None:
        mix, x = backend.mix_streams(s, weights, mix)
    else:
        for _ in range(iterations):
            mix = mix / (mix.sum(-2, keepdim=True) + 1e-12)
            mix = mix / (mix.sum(-1, keepdim=True) + 1e-12)
        x = torch.einsum("tn,tnc->tc", weights.float(), s.float())
    x = grouped_rms(_stream_cast(x, s.dtype), norm, sizes)
    return x, _stream_cast(2 * post.sigmoid(), s.dtype), _stream_cast(mix, s.dtype)


def grouped_mhc_post(s, out, post, mix, fused):
    backend = get_mhc(s) if fused else None
    if backend is not None:
        return backend.merge_streams(s, out, post, mix)
    spread = torch.einsum("tn,tc->tnc", post.float(), out.float())
    return _stream_cast(torch.bmm(mix.float(), s.float()) + spread, s.dtype)


def rotate(x, rope):
    sin, cos = rope[:, None].float().chunk(2, dim=-1)
    half = sin.size(-1)
    a, b, tail = x.split((half, half, x.size(-1) - 2 * half), dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin, tail), dim=-1).bfloat16()
