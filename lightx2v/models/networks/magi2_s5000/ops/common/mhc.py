# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""mHC (manifold-constrained hyper-connection) inference kernels: the pre-mixing of a branch's input (H activations,
Sinkhorn and the Hpre stream mix) and the residual hyper-connection."""

import os
from typing import Optional

import torch
import triton
import triton.language as tl

from ..musa.mhc import mate_mhc_prenorm_gemm_sqrsum


# 384 MiB of 400B residual rows (4 * 6144 BF16) a step.
_IN_PLACE_ROWS = 8192


@triton.jit(do_not_specialize=["M"])
def _pre_finish_kernel(
    d_ptr,
    q_ptr,
    x_ptr,
    alpha_ptr,
    bias_ptr,
    post_ptr,
    res_ptr,
    out_ptr,
    scale,
    norm_eps,
    sk_eps,
    M,
    N: tl.constexpr,
    HIDDEN: tl.constexpr,
    SPLITS: tl.constexpr,
    NUM_ITERS: tl.constexpr,
    ROW_PATTERN: tl.constexpr,
    LEGACY_SOFTMAX: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per row: reduces the K splits of the projection ``d`` (SPLITS, M, N * (N + 2)) and of the squared
    sum ``q`` (SPLITS, M), finishes RMSNorm, applies the pre/post sigmoids and Sinkhorn, and mixes the streams."""
    W: tl.constexpr = N * (N + 2)
    row = tl.program_id(0)
    split = tl.arange(0, SPLITS)
    inv = tl.rsqrt(tl.sum(tl.load(q_ptr + split * M + row), 0) / (N * HIDDEN) + norm_eps)
    i = tl.arange(0, N)
    base = d_ptr + split[:, None] * M * W + row * W
    h_pre = tl.sum(tl.load(base + i[None, :]), 0) * inv
    h_post = tl.sum(tl.load(base + N + i[None, :]), 0) * inv
    pre = tl.sigmoid(tl.load(alpha_ptr) * scale * h_pre + tl.load(bias_ptr + i)).to(out_ptr.dtype.element_ty)
    post = 2.0 * tl.sigmoid(tl.load(alpha_ptr + 1) * scale * h_post + tl.load(bias_ptr + N + i))
    r = tl.arange(0, N * N)
    h_res = tl.sum(tl.load(base + 2 * N + r[None, :]), 0) * inv
    z = (tl.load(alpha_ptr + 2) * scale * h_res + tl.load(bias_ptr + 2 * N + r)).reshape(N, N)
    if LEGACY_SOFTMAX:
        z = tl.exp(z - tl.max(tl.max(z, 1), 0))
    else:
        z = tl.exp(z - tl.max(z, 1)[:, None])
        z = z / tl.sum(z, 1)[:, None] + sk_eps
    if ROW_PATTERN:
        for _ in range(NUM_ITERS):
            z = z / (tl.sum(z, 0)[None, :] + sk_eps)
            z = z / (tl.sum(z, 1)[:, None] + sk_eps)
    else:
        z = z / (tl.sum(z, 0)[None, :] + sk_eps)
        for _ in range(NUM_ITERS - 1):
            z = z / (tl.sum(z, 1)[:, None] + sk_eps)
            z = z / (tl.sum(z, 0)[None, :] + sk_eps)
    tl.store(post_ptr + row * N + i, post.to(post_ptr.dtype.element_ty))
    tl.store(res_ptr + row * N * N + r, z.reshape(N * N).to(res_ptr.dtype.element_ty))
    # 400B residual rows are 4 * 6144 elements: row offsets pass 2**31 beyond ~87K tokens per rank.
    x_row = x_ptr + row.to(tl.int64) * N * HIDDEN
    out_row = out_ptr + row.to(tl.int64) * HIDDEN
    c = tl.arange(0, BLOCK)
    for start in tl.range(0, HIDDEN, BLOCK):
        mask = start + c < HIDDEN
        x = tl.load(x_row + i[:, None] * HIDDEN + start + c[None, :], mask=mask[None, :], other=0.0).to(tl.float32)
        tl.store(out_row + start + c, tl.sum(pre.to(tl.float32)[:, None] * x, 0), mask=mask)


def _mhc_pre_meta(s, *_):
    rows, n, hidden = s.shape
    return s.new_empty(rows, n), s.new_empty(rows, n, n), s.new_empty(rows, hidden)


@torch.no_grad()
def mhc_pre(
    s: torch.Tensor,
    norm_weight: torch.Tensor,
    group_sizes: list[int],
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    matmul_scale: float,
    num_iters: int,
    norm_eps: float,
    sk_eps: float,
    row_pattern: bool,
    legacy_softmax: bool,
    split_rows: Optional[list[int]] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """One mHC branch of the residual rows ``s`` (M, N, C) grouped by modality: RMSNorm (``norm_weight`` + 1 per
    group) projected onto ``phi`` (N * C, N * (N + 2)), whose pre, post and res columns ``alpha`` (3,) scales and
    ``bias`` (N * (N + 2),) shifts. ``split_rows``: each group's rows on the CP-8 rank holding these rows, which
    decide the projection's K split (None: from this rank's rows). Returns h_post (M, N), Sinkhorn h_res (M, N, N)
    and the Hpre-mixed input (M, C) in ``s.dtype``."""
    rows, n, hidden = s.shape
    if sum(group_sizes) != rows:
        # The outputs are allocated whole and written a group at a time: a row in no group stays uninitialised.
        raise ValueError(f"mHC group sizes {group_sizes} cover {sum(group_sizes)} of {rows} rows")
    # Contiguous: the kernels address a row by a hard-coded n * hidden, which a reshaped row-strided view has not.
    x = s.reshape(rows, n * hidden).contiguous()
    # RMSNorm's weight commutes with the projection, so phi absorbs it and the GEMM reads the raw residual.
    weights = ((norm_weight.view(-1, n * hidden) + 1.0)[:, :, None] * phi).mT.contiguous()
    post, res, out = _mhc_pre_meta(s)
    project = mate_mhc_prenorm_gemm_sqrsum
    start = 0
    for index, (count, weight) in enumerate(zip(group_sizes, weights)):
        if count:
            group = slice(start, start + count)
            d, q = project(x[group], weight, len(group_sizes), None if split_rows is None else split_rows[index])
            _pre_finish_kernel[(count,)](
                d,
                q,
                x[group],
                alpha,
                bias,
                post[group],
                res[group],
                out[group],
                matmul_scale,
                norm_eps,
                sk_eps,
                count,
                N=n,
                HIDDEN=hidden,
                SPLITS=d.shape[0],
                NUM_ITERS=num_iters,
                ROW_PATTERN=row_pattern,
                LEGACY_SOFTMAX=legacy_softmax,
                BLOCK=min(1024, triton.next_power_of_2(hidden)),
                num_warps=4,
            )
        start += count
    return post, res, out


@triton.jit
def _hyper_connect_fwd_kernel(
    res_ptr,
    out_ptr,
    h_post_ptr,
    h_res_ptr,
    output_ptr,
    stride_res_t,
    stride_res_n,
    stride_res_c,
    stride_out_t,
    stride_out_c,
    stride_h_post_t,
    stride_h_post_n,
    stride_h_res_t,
    stride_h_res_n,
    stride_h_res_n2,
    stride_output_t,
    stride_output_n,
    stride_output_c,
    n_stream: tl.constexpr,
    hidden_size: tl.constexpr,
    block_size_c: tl.constexpr,
):
    # 400B residual rows are 4 * 6144 elements: row offsets pass 2**31 beyond ~87K tokens per rank.
    t = tl.program_id(0).to(tl.int64)
    i_offsets = tl.arange(0, n_stream)
    j_offsets = tl.arange(0, n_stream)
    c_offsets_base = tl.arange(0, block_size_c)

    h_post = tl.load(h_post_ptr + t * stride_h_post_t + i_offsets * stride_h_post_n).to(tl.float32)
    h_res = tl.load(
        h_res_ptr + t * stride_h_res_t + i_offsets[:, None] * stride_h_res_n + j_offsets[None, :] * stride_h_res_n2
    ).to(tl.float32)

    for c_start in tl.range(0, hidden_size, block_size_c):
        c_offsets = c_start + c_offsets_base
        c_mask = c_offsets < hidden_size
        out_row = tl.load(out_ptr + t * stride_out_t + c_offsets * stride_out_c, mask=c_mask, other=0.0).to(tl.float32)

        for i in tl.static_range(0, n_stream):
            acc = tl.zeros([block_size_c], dtype=tl.float32)
            for j in tl.static_range(0, n_stream):
                h_res_ij = tl.sum(
                    tl.where((tl.arange(0, n_stream)[:, None] == i) & (tl.arange(0, n_stream)[None, :] == j), h_res, 0.0)
                )
                res_row = tl.load(
                    res_ptr + t * stride_res_t + j * stride_res_n + c_offsets * stride_res_c, mask=c_mask, other=0.0
                ).to(tl.float32)
                acc += h_res_ij * res_row

            h_post_i = tl.sum(tl.where(tl.arange(0, n_stream) == i, h_post, 0.0))
            acc += h_post_i * out_row
            tl.store(
                output_ptr + t * stride_output_t + i * stride_output_n + c_offsets * stride_output_c,
                acc.to(output_ptr.dtype.element_ty),
                mask=c_mask,
            )


@triton.jit
def _hyper_connect_inplace4_kernel(
    res_ptr,
    out_ptr,
    h_post_ptr,
    h_res_ptr,
    stride_res_t,
    stride_res_n,
    stride_res_c,
    stride_out_t,
    stride_out_c,
    stride_h_post_t,
    stride_h_post_n,
    stride_h_res_t,
    stride_h_res_n,
    stride_h_res_n2,
    hidden_size: tl.constexpr,
    block_size_c: tl.constexpr,
):
    """``_hyper_connect_fwd_kernel`` for four streams, written over ``res``: a column block's four residual rows are
    all loaded before any of its outputs is stored, and each output sums the same products in the same order."""
    t = tl.program_id(0).to(tl.int64)
    i_offsets = tl.arange(0, 4)
    j_offsets = tl.arange(0, 4)
    c_offsets_base = tl.arange(0, block_size_c)
    h_post = tl.load(h_post_ptr + t * stride_h_post_t + i_offsets * stride_h_post_n).to(tl.float32)
    h_res = tl.load(
        h_res_ptr + t * stride_h_res_t + i_offsets[:, None] * stride_h_res_n + j_offsets[None, :] * stride_h_res_n2
    ).to(tl.float32)
    row = res_ptr + t * stride_res_t
    for c_start in tl.range(0, hidden_size, block_size_c):
        c_offsets = c_start + c_offsets_base
        c_mask = c_offsets < hidden_size
        out_row = tl.load(out_ptr + t * stride_out_t + c_offsets * stride_out_c, mask=c_mask, other=0.0).to(tl.float32)
        r0 = tl.load(row + 0 * stride_res_n + c_offsets * stride_res_c, mask=c_mask, other=0.0).to(tl.float32)
        r1 = tl.load(row + 1 * stride_res_n + c_offsets * stride_res_c, mask=c_mask, other=0.0).to(tl.float32)
        r2 = tl.load(row + 2 * stride_res_n + c_offsets * stride_res_c, mask=c_mask, other=0.0).to(tl.float32)
        r3 = tl.load(row + 3 * stride_res_n + c_offsets * stride_res_c, mask=c_mask, other=0.0).to(tl.float32)
        for i in tl.static_range(0, 4):
            acc = tl.zeros([block_size_c], dtype=tl.float32)
            acc += tl.sum(tl.where((tl.arange(0, 4)[:, None] == i) & (tl.arange(0, 4)[None, :] == 0), h_res, 0.0)) * r0
            acc += tl.sum(tl.where((tl.arange(0, 4)[:, None] == i) & (tl.arange(0, 4)[None, :] == 1), h_res, 0.0)) * r1
            acc += tl.sum(tl.where((tl.arange(0, 4)[:, None] == i) & (tl.arange(0, 4)[None, :] == 2), h_res, 0.0)) * r2
            acc += tl.sum(tl.where((tl.arange(0, 4)[:, None] == i) & (tl.arange(0, 4)[None, :] == 3), h_res, 0.0)) * r3
            h_post_i = tl.sum(tl.where(tl.arange(0, 4) == i, h_post, 0.0))
            acc += h_post_i * out_row
            tl.store(row + i * stride_res_n + c_offsets * stride_res_c, acc.to(res_ptr.dtype.element_ty), mask=c_mask)


# MAGI2_MHC_INPLACE (default on): four-stream hyper connections write the residual in place in one kernel instead of
# into a temporary that is then copied back (S5000: the copy was 43 ms a 10 s base step, 210 ms a 10 s SR step).
_MHC_INPLACE = os.environ.get("MAGI2_MHC_INPLACE", "1") == "1"
# Column block and warps of the in-place kernel: 8 columns a thread was fastest on S5000 (SR 74k x 3072: 5.98 ms
# with the copy, 3.31 in place; base 9k x 6144: 1.48 -> 0.84), every setting bit-equal to the copy path.
_INPLACE_BLOCK, _INPLACE_WARPS = 1024, 4


def _hyper_connect_meta(res, out, h_post, h_res):
    return torch.empty(res.shape, device=res.device, dtype=res.dtype)

def hyper_connect(res: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
    """``h_res @ res + h_post * out`` per token, accumulated in FP32 and written in ``res.dtype``."""
    _, n_stream, hidden_size = res.shape
    output = _hyper_connect_meta(res, out, h_post, h_res)
    _hyper_connect_fwd_kernel[(res.size(0),)](
        res,
        out,
        h_post,
        h_res,
        output,
        res.stride(0),
        res.stride(1),
        res.stride(2),
        out.stride(0),
        out.stride(1),
        h_post.stride(0),
        h_post.stride(1),
        h_res.stride(0),
        h_res.stride(1),
        h_res.stride(2),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        n_stream,
        hidden_size,
        256,
        num_warps=4,
    )
    return output


def hyper_connect_(res: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor) -> torch.Tensor:
    """:func:`hyper_connect` written over ``res``, which it returns, ``_IN_PLACE_ROWS`` tokens at a time. Not an op:
    for eager callers only, which have no buffer reuse to hand the dead residual's memory to the new one."""
    if _MHC_INPLACE and res.shape[1] == 4 and res.shape[0]:
        _hyper_connect_inplace4_kernel[(res.size(0),)](
            res,
            out,
            h_post,
            h_res,
            res.stride(0),
            res.stride(1),
            res.stride(2),
            out.stride(0),
            out.stride(1),
            h_post.stride(0),
            h_post.stride(1),
            h_res.stride(0),
            h_res.stride(1),
            h_res.stride(2),
            res.shape[2],
            _INPLACE_BLOCK,
            num_warps=_INPLACE_WARPS,
        )
        return res
    for start in range(0, res.shape[0], _IN_PLACE_ROWS):
        rows = slice(start, start + _IN_PLACE_ROWS)
        res[rows] = hyper_connect(res[rows], out[rows], h_post[rows], h_res[rows])
    return res
