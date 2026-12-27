# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
import triton
import triton.language as tl

from lightx2v_platform.ops.utils.staging import staging_buffer


@triton.jit
def _qknorm_rope_pack_kernel(
    qkv_ptr,
    qn_w_ptr,
    kn_w_ptr,
    rope_ptr,
    mod_ptr,
    out_ptr,
    T,
    qkv_stride_t: tl.int64,
    eps,
    num_q: tl.constexpr,
    num_kv: tl.constexpr,
    sp_size: tl.constexpr,
    local_q: tl.constexpr,
    local_kv: tl.constexpr,
    num_modality: tl.constexpr,
    D: tl.constexpr,
    ROT_D: tl.constexpr,
    BT: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    tmask = t < T

    local_heads: tl.constexpr = local_q + 2 * local_kv
    HALF_ROT: tl.constexpr = ROT_D // 2

    if h < num_q:
        sp_r = h // local_q
        dest_h = h % local_q
    elif h < num_q + num_kv:
        hk = h - num_q
        sp_r = hk // local_kv
        dest_h = local_q + (hk % local_kv)
    else:
        hv = h - num_q - num_kv
        sp_r = hv // local_kv
        dest_h = local_q + local_kv + (hv % local_kv)

    src_base = t * qkv_stride_t + h * D
    dst_base = ((sp_r * T + t) * local_heads + dest_h) * D

    if h >= num_q + num_kv:
        d_full = tl.arange(0, D)
        val = tl.load(qkv_ptr + src_base[:, None] + d_full[None, :], mask=tmask[:, None])
        tl.store(out_ptr + dst_base[:, None] + d_full[None, :], val, mask=tmask[:, None])
        return

    PASS_D: tl.constexpr = D - ROT_D
    d64 = tl.arange(0, 64)
    d_pass = tl.arange(0, 64)
    m_rot = tmask[:, None] & (d64[None, :] < HALF_ROT)
    m_pass = tmask[:, None] & (d_pass[None, :] < PASS_D)

    a = tl.load(qkv_ptr + src_base[:, None] + d64[None, :], mask=m_rot, other=0.0).to(tl.float32)
    b = tl.load(qkv_ptr + src_base[:, None] + HALF_ROT + d64[None, :], mask=m_rot, other=0.0).to(tl.float32)
    c = tl.load(qkv_ptr + src_base[:, None] + ROT_D + d_pass[None, :], mask=m_pass, other=0.0).to(tl.float32)

    sum_sq = tl.sum(a * a, axis=1) + tl.sum(b * b, axis=1) + tl.sum(c * c, axis=1)
    inv_rms = tl.rsqrt(sum_sq * (1.0 / D) + eps)

    nw_ptr = qn_w_ptr if h < num_q else kn_w_ptr
    if num_modality == 1:
        nw_a = tl.load(nw_ptr + d64, mask=d64 < HALF_ROT, other=0.0)[None, :]
        nw_b = tl.load(nw_ptr + HALF_ROT + d64, mask=d64 < HALF_ROT, other=0.0)[None, :]
        nw_c = tl.load(nw_ptr + ROT_D + d_pass, mask=d_pass < PASS_D, other=0.0)[None, :]
    else:
        mod = tl.load(mod_ptr + t, mask=tmask, other=0)
        nw_base = mod[:, None] * D
        nw_a = tl.load(nw_ptr + nw_base + d64[None, :], mask=m_rot, other=0.0)
        nw_b = tl.load(nw_ptr + nw_base + HALF_ROT + d64[None, :], mask=m_rot, other=0.0)
        nw_c = tl.load(nw_ptr + nw_base + ROT_D + d_pass[None, :], mask=m_pass, other=0.0)

    na = a * inv_rms[:, None] * nw_a
    nb = b * inv_rms[:, None] * nw_b
    nc = c * inv_rms[:, None] * nw_c

    sin = tl.load(rope_ptr + t[:, None] * ROT_D + d64[None, :], mask=m_rot, other=0.0)
    cos = tl.load(rope_ptr + t[:, None] * ROT_D + HALF_ROT + d64[None, :], mask=m_rot, other=1.0)

    out_a = na * cos - nb * sin
    out_b = nb * cos + na * sin
    tl.store(out_ptr + dst_base[:, None] + d64[None, :], out_a.to(out_ptr.dtype.element_ty), mask=m_rot)
    tl.store(out_ptr + dst_base[:, None] + HALF_ROT + d64[None, :], out_b.to(out_ptr.dtype.element_ty), mask=m_rot)
    tl.store(out_ptr + dst_base[:, None] + ROT_D + d_pass[None, :], nc.to(out_ptr.dtype.element_ty), mask=m_pass)


@triton.jit
def _unpack_qkv_kernel(
    recv_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    S,
    local_q: tl.constexpr,
    local_kv: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    lh = tl.program_id(0)
    s = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    smask = s < S
    d = tl.arange(0, D)
    local_heads: tl.constexpr = local_q + 2 * local_kv
    x = tl.load(recv_ptr + (s[:, None] * local_heads + lh) * D + d[None, :], mask=smask[:, None])
    if lh < local_q:
        tl.store(q_ptr + (s[:, None] * local_q + lh) * D + d[None, :], x, mask=smask[:, None])
    elif lh < local_q + local_kv:
        lk = lh - local_q
        tl.store(k_ptr + (s[:, None] * local_kv + lk) * D + d[None, :], x, mask=smask[:, None])
    else:
        lv = lh - local_q - local_kv
        tl.store(v_ptr + (s[:, None] * local_kv + lv) * D + d[None, :], x, mask=smask[:, None])


@triton.jit
def _unpack_out_gate_kernel(
    recv_ptr,
    gate_ptr,
    out_ptr,
    T,
    gate_stride_t: tl.int64,
    sp_size: tl.constexpr,
    local_h: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    h = tl.program_id(0)
    t = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    tmask = t < T
    d = tl.arange(0, D)
    num_q: tl.constexpr = sp_size * local_h
    sp_r = h // local_h
    lh = h % local_h
    x = tl.load(recv_ptr + (((sp_r * T + t[:, None]) * local_h + lh) * D) + d[None, :], mask=tmask[:, None], other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + t * gate_stride_t + h, mask=tmask, other=0.0).to(tl.float32)
    val = x * tl.sigmoid(g)[:, None]
    tl.store(out_ptr + (t[:, None] * num_q + h) * D + d[None, :], val.to(out_ptr.dtype.element_ty), mask=tmask[:, None])


def pack_qkv(qkv, q_norm_w, k_norm_w, rope, modality_ids, num_modality, num_q, num_kv, head_dim, eps, send_buf):
    seq_local = qkv.shape[0]
    rot_d = rope.shape[-1]
    if head_dim != 128 or rot_d % 2 or not 64 <= rot_d <= 128:
        return False
    sp_size = send_buf.shape[0]
    if qkv.stride(1) != 1:
        qkv = qkv.contiguous()
    local_q = num_q // sp_size
    local_kv = num_kv // sp_size
    _qknorm_rope_pack_kernel[(num_q + 2 * num_kv, triton.cdiv(seq_local, 16))](
        qkv,
        q_norm_w.contiguous(),
        k_norm_w.contiguous(),
        rope.contiguous(),
        modality_ids.contiguous(),
        send_buf,
        seq_local,
        qkv.stride(0),
        eps,
        num_q=num_q,
        num_kv=num_kv,
        sp_size=sp_size,
        local_q=local_q,
        local_kv=local_kv,
        num_modality=num_modality,
        D=head_dim,
        ROT_D=rot_d,
        BT=16,
        num_warps=4,
    )
    return True


def unpack_qkv(recv_buf, local_q, local_kv):
    sp_size, seq_local, total_local_heads, head_dim = recv_buf.shape
    dev = recv_buf.device
    seq_full = sp_size * seq_local
    q_out = staging_buffer(("uq", dev.index), (seq_full, local_q, head_dim), recv_buf.dtype, dev)
    k_out = staging_buffer(("uk", dev.index), (seq_full, local_kv, head_dim), recv_buf.dtype, dev)
    v_out = staging_buffer(("uv", dev.index), (seq_full, local_kv, head_dim), recv_buf.dtype, dev)
    _unpack_qkv_kernel[(total_local_heads, triton.cdiv(seq_full, 16))](
        recv_buf.view(seq_full, total_local_heads, head_dim),
        q_out,
        k_out,
        v_out,
        seq_full,
        local_q=local_q,
        local_kv=local_kv,
        D=head_dim,
        BT=16,
        num_warps=4,
    )
    return q_out, k_out, v_out


def out_gate(recv_buf, gate):
    sp_size, seq_local, local_h, head_dim = recv_buf.shape
    if gate.stride(1) != 1:
        gate = gate.contiguous()
    res = torch.empty((seq_local, sp_size * local_h * head_dim), dtype=recv_buf.dtype, device=recv_buf.device)
    _unpack_out_gate_kernel[(sp_size * local_h, triton.cdiv(seq_local, 16))](
        recv_buf,
        gate,
        res,
        seq_local,
        gate.stride(0),
        sp_size=sp_size,
        local_h=local_h,
        D=head_dim,
        BT=16,
        num_warps=4,
    )
    return res
