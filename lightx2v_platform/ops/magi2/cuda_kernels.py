"""Triton kernels shared by the native and module-based MAGI-2 CUDA paths."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.utils.weak import WeakTensorKeyDictionary

_NUM_SMS_CACHE: dict[int, int] = {}
_TRITON_ALLOC_SET = False
_GATE_BF16X3_CACHE = WeakTensorKeyDictionary()


def clear_gate_cache() -> None:
    _GATE_BF16X3_CACHE.clear()


def _ensure_triton_allocator(device: torch.device) -> int:
    global _TRITON_ALLOC_SET
    if not _TRITON_ALLOC_SET:
        triton.set_allocator(lambda size, align, stream: torch.empty(size, device="cuda", dtype=torch.int8))
        _TRITON_ALLOC_SET = True
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _NUM_SMS_CACHE:
        _NUM_SMS_CACHE[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _NUM_SMS_CACHE[idx]


def magi2_split_bf16x3(w: torch.Tensor) -> torch.Tensor:
    """Split FP32 weight [..] into BF16 [3, ..] such that w == hi + mid + lo to FP32 precision."""
    w = w.float()
    hi = w.bfloat16()
    r = w - hi.float()
    mid = r.bfloat16()
    lo = (r - mid.float()).bfloat16()
    return torch.stack([hi, mid, lo]).contiguous()


def get_gate_bf16x3(gate_fp32: torch.Tensor) -> torch.Tensor:
    """Return cached BF16x3 decomposition of an FP32 router gate parameter."""
    # A graph replay can load different router weights into the same offload slot.
    if gate_fp32.is_cuda and torch.cuda.is_current_stream_capturing():
        return magi2_split_bf16x3(gate_fp32)
    try:
        ver = gate_fp32._version
    except RuntimeError:
        ver = 0
    key = (gate_fp32.data_ptr(), ver, tuple(gate_fp32.shape), gate_fp32.device)
    cached = _GATE_BF16X3_CACHE.get(gate_fp32)
    if cached is not None and cached[0] == key:
        return cached[1]
    gate3 = magi2_split_bf16x3(gate_fp32)
    _GATE_BF16X3_CACHE[gate_fp32] = (key, gate3)
    return gate3


_GL_BN, _GL_BK, _GL_STAGES = 128, 64, 8


def _gluon_up_ok(a: torch.Tensor, w13: torch.Tensor, bm: int, has_gluon: bool) -> bool:
    k, n2 = a.shape[1], w13.shape[1]
    return has_gluon and bm == 128 and a.is_cuda and torch.cuda.get_device_capability(a.device)[0] == 9 and k % _GL_BK == 0 and k <= 512 and n2 % (2 * _GL_BN) == 0


@triton.jit
def _route_tokens_kernel(
    tok_ptr,
    gate_ptr,
    bias_ptr,
    ids_ptr,
    w_ptr,
    cnt_ptr,
    rank_ptr,
    tokens,
    heads,
    route_scale,
    norm_eps,
    D: tl.constexpr,
    E: tl.constexpr,
    TOP_K: tl.constexpr,
    NORM: tl.constexpr,
    BT: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GSTRIDE: tl.constexpr,
):
    head = tl.program_id(0).to(tl.int64)
    t = tl.program_id(1).to(tl.int64) * BT + tl.arange(0, BT)
    tmask = t < tokens
    e = tl.arange(0, E)
    dd = tl.arange(0, BD)
    acc = tl.zeros([BT, E], dtype=tl.float32)
    for d0 in tl.static_range(0, D, BD):
        x = tl.load(
            tok_ptr + (t[:, None] * heads + head) * D + d0 + dd[None, :],
            mask=tmask[:, None],
            other=0.0,
        )
        off = (head * E + e[None, :]) * D + d0 + dd[:, None]
        acc = tl.dot(x, tl.load(gate_ptr + off), acc)
        acc = tl.dot(x, tl.load(gate_ptr + GSTRIDE + off), acc)
        acc = tl.dot(x, tl.load(gate_ptr + 2 * GSTRIDE + off), acc)
    score = tl.sigmoid(acc)
    bias = tl.load(bias_ptr + head * E + e)
    biased = score + bias[None, :]
    kk = tl.arange(0, BLOCK_K)
    sel_ids = tl.zeros([BT, BLOCK_K], dtype=tl.int32)
    sel_w = tl.zeros([BT, BLOCK_K], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        best = tl.max(biased, axis=1)
        idx = tl.min(tl.where(biased == best[:, None], e[None, :], E), axis=1)
        hit = e[None, :] == idx[:, None]
        wk = tl.sum(tl.where(hit, score, 0.0), axis=1)
        sel_ids = tl.where(kk[None, :] == k, idx[:, None], sel_ids)
        sel_w = tl.where(kk[None, :] == k, wk[:, None], sel_w)
        biased = tl.where(hit, float("-inf"), biased)
        rank = tl.atomic_add(cnt_ptr + head * E + idx, 1, mask=tmask, sem="relaxed")
        tl.store(rank_ptr + (t * heads + head) * TOP_K + k, rank, mask=tmask)
    if NORM:
        total = tl.sum(tl.abs(sel_w), axis=1)
        sel_w = sel_w / tl.maximum(total, norm_eps)[:, None]
    sel_w = sel_w * route_scale
    row = t * heads + head
    m = tmask[:, None] & (kk[None, :] < TOP_K)
    tl.store(
        ids_ptr + row[:, None] * TOP_K + kk[None, :],
        (sel_ids + (head * E).to(tl.int32)).to(ids_ptr.dtype.element_ty),
        mask=m,
    )
    tl.store(w_ptr + row[:, None] * TOP_K + kk[None, :], sel_w, mask=m)


@triton.jit
def _align_scan_kernel(cnt_ptr, off_ptr, npp_ptr, E, BM: tl.constexpr, BLOCK: tl.constexpr):
    e = tl.arange(0, BLOCK)
    c = tl.load(cnt_ptr + e, mask=e < E, other=0)
    p = (c + BM - 1) // BM * BM
    incl = tl.cumsum(p, 0)
    tl.store(off_ptr + e, incl - p, mask=e < E)
    tl.store(npp_ptr, tl.sum(p, 0))


@triton.jit
def _combine_kernel(
    y_ptr,
    pos_ptr,
    w_ptr,
    out_ptr,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, D)
    acc = tl.zeros([D], dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        p = tl.load(pos_ptr + row * TOP_K + k).to(tl.int64)
        w = tl.load(w_ptr + row * TOP_K + k)
        acc += w * tl.load(y_ptr + p * D + d).to(tl.float32)
    tl.store(out_ptr + row * D + d, acc.to(out_ptr.dtype.element_ty))


@triton.jit
def _down_bf16_kernel(
    h_ptr,
    w_ptr,
    blk_e_ptr,
    npp_ptr,
    y_ptr,
    m_max,
    num_w_rows,
    NUM_SMS: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    start = tl.program_id(0)
    NT: tl.constexpr = N // BN
    KT: tl.constexpr = K // BK
    tiles = (tl.load(npp_ptr) // BM) * NT
    hd = tl.make_tensor_descriptor(h_ptr, shape=[m_max, K], strides=[K, 1], block_shape=[BM, BK])
    wd = tl.make_tensor_descriptor(w_ptr, shape=[num_w_rows, K], strides=[K, 1], block_shape=[BN, BK])
    yd = tl.make_tensor_descriptor(y_ptr, shape=[m_max, N], strides=[N, 1], block_shape=[BM, BN])
    acc = tl.zeros([BM, BN], dtype=tl.float32)
    ki = -1
    tile = start - NUM_SMS
    pm = 0
    pn = 0
    e = 0
    for _ in tl.range(0, tl.cdiv(tiles - start, NUM_SMS) * KT, flatten=True):
        ki = tl.where(ki == KT - 1, 0, ki + 1)
        if ki == 0:
            tile += NUM_SMS
            pm = tile // NT
            pn = tile % NT
            e = tl.maximum(tl.load(blk_e_ptr + pm), 0)
        x = hd.load([pm * BM, ki * BK])
        y = wd.load([e * N + pn * BN, ki * BK])
        acc = tl.dot(x, y.T, acc)
        if ki == KT - 1:
            yd.store([pm * BM, pn * BN], acc.to(y_ptr.dtype.element_ty))
            acc = tl.zeros([BM, BN], dtype=tl.float32)


@triton.jit
def _mhc_rmsnorm_proj_kernel(
    streams_ptr,
    w_ptr,
    alpha_pre_ptr,
    bias_pre_ptr,
    gate_pre_ptr,
    h_post_ptr,
    h_res_ptr,
    T,
    matmul_scale,
    eps,
    K: tl.constexpr,
    NUM_STREAM: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    N_PAD: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid * BT + tl.arange(0, BT)
    tmask = t < T
    k_offs = tl.arange(0, BK)
    n_offs = tl.arange(0, N_PAD)
    acc = tl.zeros([BT, N_PAD], dtype=tl.float32)
    sum_sq = tl.zeros([BT], dtype=tl.float32)
    for k0 in tl.range(0, K, BK):
        xb = tl.load(streams_ptr + t[:, None] * K + k0 + k_offs[None, :], mask=tmask[:, None], other=0.0)
        xf = xb.to(tl.float32)
        sum_sq += tl.sum(xf * xf, axis=1)
        wb = tl.load(w_ptr + (k0 + k_offs[:, None]) * N_PAD + n_offs[None, :])
        acc = tl.dot(xb, wb, acc)
    inv_rms = tl.rsqrt(sum_sq * (1.0 / K) + eps)
    fused = acc * inv_rms[:, None]

    offs_n = tl.arange(0, NUM_STREAM)
    f_t = tl.reshape(fused, (BT, 8, NUM_STREAM))
    # Columns 0..3 -> h_pre (slice 0), columns 4..7 -> h_post (slice 1), columns 8..23 -> h_res.
    h_pre = tl.sum(tl.where((tl.arange(0, 8)[None, :, None] == 0), f_t, 0.0), axis=1)
    h_post = tl.sum(tl.where((tl.arange(0, 8)[None, :, None] == 1), f_t, 0.0), axis=1)
    a_pre = tl.load(alpha_pre_ptr)
    b_pre = tl.load(bias_pre_ptr + offs_n)
    gate_pre = tl.sigmoid(a_pre * matmul_scale * h_pre + b_pre[None, :])
    tl.store(gate_pre_ptr + t[:, None] * NUM_STREAM + offs_n[None, :], gate_pre, mask=tmask[:, None])
    tl.store(h_post_ptr + t[:, None] * NUM_STREAM + offs_n[None, :], h_post, mask=tmask[:, None])

    offs_res = tl.arange(0, NUM_STREAM * NUM_STREAM)
    res_mask = n_offs[:, None] == (8 + offs_res[None, :])
    h_res = tl.sum(tl.where(res_mask[None, :, :], fused[:, :, None], 0.0), axis=1)
    tl.store(h_res_ptr + t[:, None] * (NUM_STREAM * NUM_STREAM) + offs_res[None, :], h_res, mask=tmask[:, None])


@triton.jit
def _mhc_mix_input_rmsnorm_kernel(
    streams_ptr,
    gate_pre_ptr,
    out_nw_ptr,
    mod_ptr,
    out_ptr,
    hidden,
    eps,
    NUM_STREAM: tl.constexpr,
    out_num_modality: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    offs_c = tl.arange(0, BLOCK_C)
    mask_c = offs_c < hidden
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for j in tl.static_range(NUM_STREAM):
        g = tl.load(gate_pre_ptr + token * NUM_STREAM + j).to(streams_ptr.dtype.element_ty).to(tl.float32)
        s = tl.load(streams_ptr + (token * NUM_STREAM + j) * hidden + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        acc += g * s
    x_bf = acc.to(streams_ptr.dtype.element_ty)
    x_f = tl.where(mask_c, x_bf.to(tl.float32), 0.0)
    inv_rms = tl.rsqrt(tl.sum(x_f * x_f, axis=0) * (1.0 / hidden) + eps)
    if out_num_modality == 1:
        nw = tl.load(out_nw_ptr + offs_c, mask=mask_c, other=0.0)
    else:
        mod = tl.load(mod_ptr + token)
        nw = tl.load(out_nw_ptr + mod * hidden + offs_c, mask=mask_c, other=0.0)
    out = x_f * inv_rms * nw
    tl.store(out_ptr + token * hidden + offs_c, out.to(out_ptr.dtype.element_ty), mask=mask_c)


@triton.jit
def _mhc_sinkhorn_post_kernel(
    h_post_ptr,
    h_res_ptr,
    post_ptr,
    res_ptr,
    T,
    alpha_post_ptr,
    alpha_res_ptr,
    matmul_scale,
    bias_post_ptr,
    b_res_ptr,
    eps,
    ITERS: tl.constexpr,
    N: tl.constexpr,
    BT: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid * BT + tl.arange(0, BT)
    tmask = t < T
    offs_n = tl.arange(0, N)
    offs_nn = tl.arange(0, N * N)

    h_post = tl.load(h_post_ptr + t[:, None] * N + offs_n[None, :], mask=tmask[:, None], other=0.0)
    alpha_post = tl.load(alpha_post_ptr)
    b_post = tl.load(bias_post_ptr + offs_n)
    post = 2.0 * tl.sigmoid(alpha_post * matmul_scale * h_post + b_post[None, :])
    tl.store(post_ptr + t[:, None] * N + offs_n[None, :], post, mask=tmask[:, None])

    h_res = tl.load(h_res_ptr + t[:, None] * (N * N) + offs_nn[None, :], mask=tmask[:, None], other=0.0)
    alpha_res = tl.load(alpha_res_ptr)
    b_res = tl.load(b_res_ptr + offs_nn)
    h = alpha_res * matmul_scale * h_res + b_res[None, :]
    m = tl.exp(h - tl.max(h, axis=1)[:, None])
    m = tl.reshape(m, (BT, N, N))
    for _ in tl.static_range(ITERS):
        m = m / (tl.sum(m, axis=1)[:, None, :] + eps)
        m = m / (tl.sum(m, axis=2)[:, :, None] + eps)
    tl.store(res_ptr + t[:, None] * (N * N) + offs_nn[None, :], tl.reshape(m, (BT, N * N)), mask=tmask[:, None])


@triton.jit
def _mhc_mix_output_kernel(
    streams_ptr,
    block_out_ptr,
    post_ptr,
    res_ptr,
    out_ptr,
    hidden,
    NUM_STREAM: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    token = tl.program_id(0)
    offs_c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_c = offs_c < hidden
    offs_n = tl.arange(0, NUM_STREAM)

    acc = tl.zeros([NUM_STREAM, BLOCK_C], dtype=tl.float32)
    for j in tl.static_range(NUM_STREAM):
        stream = tl.load(streams_ptr + (token * NUM_STREAM + j) * hidden + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        res = tl.load(res_ptr + token * NUM_STREAM * NUM_STREAM + offs_n * NUM_STREAM + j)
        acc += res[:, None] * stream[None, :]

    written = tl.load(block_out_ptr + token * hidden + offs_c, mask=mask_c, other=0.0)
    post = tl.load(post_ptr + token * NUM_STREAM + offs_n)
    acc += post[:, None] * written.to(tl.float32)[None, :]

    tl.store(
        out_ptr + (token * NUM_STREAM + offs_n[:, None]) * hidden + offs_c[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_c[None, :],
    )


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
