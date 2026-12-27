# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
import triton
import triton.language as tl

from lightx2v_platform.ops.utils.staging import staging_buffer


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


def mhc_pre_norm(streams, w_phi_pad, alpha_pre, bias_pre, matmul_scale, mhc_eps, out_norm_weight, out_norm_eps, modality_ids, runs, out_num_modality):
    tokens, num_stream, hidden = streams.shape
    k_dim = num_stream * hidden
    block_c = triton.next_power_of_2(hidden)
    if num_stream != 4 or k_dim % 128 or streams.dtype != torch.bfloat16 or block_c > 8192:
        return None
    if not streams.is_contiguous():
        streams = streams.contiguous()
    dev = streams.device
    gate_pre = staging_buffer(("mhc_gpre", dev.index), (tokens, num_stream), torch.float32, dev)
    h_post = torch.empty((tokens, num_stream), dtype=torch.float32, device=dev)
    h_res = torch.empty((tokens, num_stream, num_stream), dtype=torch.float32, device=dev)
    x_norm = torch.empty((tokens, hidden), dtype=streams.dtype, device=dev)

    alpha_pre_f = alpha_pre.float().contiguous()
    bias_pre_f = bias_pre.float().contiguous()
    bt = 64
    for start, count, mod in runs:
        _mhc_rmsnorm_proj_kernel[(triton.cdiv(count, bt),)](
            streams[start:],
            w_phi_pad[mod],
            alpha_pre_f,
            bias_pre_f,
            gate_pre[start:],
            h_post[start:],
            h_res[start:],
            count,
            matmul_scale,
            mhc_eps,
            K=k_dim,
            NUM_STREAM=num_stream,
            BT=bt,
            BK=128,
            N_PAD=32,
            num_warps=4,
        )

    _mhc_mix_input_rmsnorm_kernel[(tokens,)](
        streams,
        gate_pre,
        out_norm_weight.float().contiguous(),
        modality_ids.contiguous(),
        x_norm,
        hidden,
        out_norm_eps,
        NUM_STREAM=num_stream,
        out_num_modality=out_num_modality,
        BLOCK_C=block_c,
        num_warps=8,
    )
    return x_norm, h_post, h_res


def mhc_mix_output(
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
) -> torch.Tensor | None:
    tokens, num_stream, hidden = streams.shape
    if num_stream != 4:
        return None
    if not streams.is_contiguous():
        streams = streams.contiguous()
    if not block_out.is_contiguous():
        block_out = block_out.contiguous()
    dev = streams.device
    post = staging_buffer(("mhc_post", dev.index), (tokens, num_stream), torch.float32, dev)
    res = staging_buffer(("mhc_res", dev.index), (tokens, num_stream, num_stream), torch.float32, dev)
    _mhc_sinkhorn_post_kernel[(triton.cdiv(tokens, 64),)](
        h_post.contiguous(),
        h_res.contiguous(),
        post,
        res,
        tokens,
        alpha_post.float().contiguous(),
        alpha_res.float().contiguous(),
        matmul_scale,
        bias_post.float().contiguous(),
        bias_res.float().contiguous().view(-1),
        eps,
        ITERS=sinkhorn_iters,
        N=num_stream,
        BT=64,
        num_warps=4,
    )
    out = torch.empty(streams.shape, dtype=streams.dtype, device=dev)
    block_c = min(1024, triton.next_power_of_2(hidden))
    _mhc_mix_output_kernel[(tokens, triton.cdiv(hidden, block_c))](
        streams,
        block_out,
        post,
        res,
        out,
        hidden,
        NUM_STREAM=num_stream,
        BLOCK_C=block_c,
        num_warps=8,
    )
    return out


@triton.jit
def _residual_kernel(src, dst, n_rows, BLOCK: tl.constexpr):
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    off = rows[:, None] * 16 + tl.arange(0, 16)[None, :]
    x = tl.load(src + off, mask=rows[:, None] < n_rows, other=0.0)
    x = tl.reshape(x, (BLOCK, 4, 4))
    for _ in tl.static_range(20):
        # Match the reduction order of the strided column and contiguous row sums.
        even, odd = tl.split(tl.reshape(tl.permute(x, (0, 2, 1)), (BLOCK, 4, 2, 2)))
        a, c = tl.split(even)
        b, d = tl.split(odd)
        x = tl.div_rn(x, (a + b + c + d)[:, None, :] + 1e-12)
        even, odd = tl.split(tl.reshape(x, (BLOCK, 4, 2, 2)))
        x = tl.div_rn(x, (tl.sum(even, 2) + tl.sum(odd, 2))[:, :, None] + 1e-12)
    tl.store(dst + off, tl.reshape(x, (BLOCK, 16)), mask=rows[:, None] < n_rows)


@triton.jit
def _mix_input_kernel(src, gates, dst, width: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    x = tl.full((BLOCK,), 0.0, tl.float32)
    for j in tl.static_range(4):
        weight = tl.load(gates + row * 4 + j).to(tl.float32)
        v = tl.load(src + (row * 4 + j) * width + cols, cols < width, other=0.0)
        x += weight * v.to(tl.float32)
    tl.store(dst + row * width + cols, x, cols < width)


def mix_streams(s, gates, residual):
    n, _, width = s.shape
    mix = s.new_empty((n, 4, 4))
    _residual_kernel[(triton.cdiv(n, 64),)](residual, mix, n, 64)
    x = s.new_empty((n, width))
    _mix_input_kernel[(n, triton.cdiv(width, 1024))](s, gates, x, width, 1024)
    return mix, x


def merge_streams(s, block_out, post, mix):
    n, streams, width = s.shape
    output = torch.empty_like(s)
    _mhc_mix_output_kernel[(n, triton.cdiv(width, 512))](s, block_out, post, mix, output, width, streams, 512)
    return output
