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

"""RMSNorm of selected rows followed by a narrow linear, written straight into those rows of the output.

magi2 PostAdapter final video/audio heads: adapter_dim (up to 4 * 6144) into 48 / 64 / 192 channels. The wide fp32
normed rows never exist; only the narrow output does.

BF16 rows run the linear on the tensor cores. The RMSNorm weight is folded into the FP32 linear weight, which goes as
three BF16 pieces that add up to it (:func:`fp32_to_bf16x3`) against the BF16 rows, and a row's 1 / rms scales its
outputs after. FP32 is a fourteenth of BF16 on S5000 and H200, a third on RTX 5090.
"""

import torch
import triton
import triton.language as tl

from .fp32_to_bf16x3 import fp32_to_bf16x3


@triton.jit
def _inv_rms(x_ptr, rows, m_ok, x_stride, K, eps, BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr):
    acc_sq = tl.zeros([BLOCK_M], dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        k = k_start + tl.arange(0, BLOCK_K)
        k_ok = k < K
        x = tl.load(x_ptr + rows[:, None] * x_stride + k[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0.0).to(
            tl.float32
        )
        acc_sq += tl.sum(x * x, axis=1)
    return tl.rsqrt(acc_sq / K + eps)


@triton.jit
def _norm_linear_rows_kernel(
    out_ptr,
    x_ptr,
    rows_ptr,
    norm_w_ptr,
    linear_w_ptr,
    num_rows,
    x_stride,
    out_stride,
    N,
    K,
    eps,
    weight_bias,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    m_ok = m < num_rows
    # 400B mHC rows are 4 * 6144 elements: offsets pass 2**31 beyond ~87K rows.
    rows = tl.load(rows_ptr + m, mask=m_ok, other=0).to(tl.int64)
    inv_rms = _inv_rms(x_ptr, rows, m_ok, x_stride, K, eps, BLOCK_M, BLOCK_K)

    n0 = tl.program_id(1) * BLOCK_N
    n = n0 + tl.arange(0, BLOCK_N)
    n_ok = n < N
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    for k_start in range(0, K, BLOCK_K):
        k = k_start + tl.arange(0, BLOCK_K)
        k_ok = k < K
        x = tl.load(x_ptr + rows[:, None] * x_stride + k[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0.0).to(
            tl.float32
        )
        wn = tl.load(norm_w_ptr + k, mask=k_ok, other=0.0).to(tl.float32)
        scaled = (x * inv_rms[:, None] * (wn[None, :] + weight_bias)).to(tl.float32)
        wl = tl.load(linear_w_ptr + n[:, None] * K + k[None, :], mask=n_ok[:, None] & k_ok[None, :], other=0.0).to(tl.float32)
        acc += tl.dot(scaled, tl.trans(wl), allow_tf32=False)
    out = out_ptr + rows[:, None] * out_stride + n[None, :]
    tl.store(out, acc, mask=m_ok[:, None] & n_ok[None, :])


@triton.jit
def _norm_linear_rows_pieces_kernel(
    out_ptr,
    x_ptr,
    rows_ptr,
    pieces_ptr,
    num_rows,
    x_stride,
    out_stride,
    N,
    K,
    eps,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PROMOTE_K: tl.constexpr,
):
    """``_norm_linear_rows_kernel`` on the tensor cores: the BF16 rows against ``pieces_ptr`` (3, N, K), the BF16
    pieces of the linear weight with the norm's folded in, smallest first."""
    m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    m_ok = m < num_rows
    rows = tl.load(rows_ptr + m, mask=m_ok, other=0).to(tl.int64)
    inv_rms = _inv_rms(x_ptr, rows, m_ok, x_stride, K, eps, BLOCK_M, BLOCK_K)

    n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_ok = n < N
    # Each piece's sum apart, added smallest first: in one sum the large piece's would take the small ones' low bits.
    small = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    mid = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    big = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    # The tensor cores' own sum drifts the longer it runs: over a 400B row's 24576 channels S5000's lands 6.0e-5 rms
    # off FP64 on outputs of about 2.5, seven times the FP32 dot's 8.8e-6. So each PROMOTE_K channels' sums start
    # afresh and join the running ones in FP32 adds, which brings it to 1.0e-6.
    for k_chunk in range(0, K, PROMOTE_K):
        part_small = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        part_mid = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        part_big = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
        for k_start in range(k_chunk, k_chunk + PROMOTE_K, BLOCK_K):
            k = k_start + tl.arange(0, BLOCK_K)
            k_ok = k < K
            x = tl.load(x_ptr + rows[:, None] * x_stride + k[None, :], mask=m_ok[:, None] & k_ok[None, :], other=0.0)
            w = pieces_ptr + n[:, None] * K + k[None, :]
            w_ok = n_ok[:, None] & k_ok[None, :]
            part_small = tl.dot(x, tl.trans(tl.load(w, mask=w_ok, other=0.0)), part_small)
            part_mid = tl.dot(x, tl.trans(tl.load(w + N * K, mask=w_ok, other=0.0)), part_mid)
            part_big = tl.dot(x, tl.trans(tl.load(w + 2 * N * K, mask=w_ok, other=0.0)), part_big)
        small += part_small
        mid += part_mid
        big += part_big
    out = out_ptr + rows[:, None] * out_stride + n[None, :]
    tl.store(out, (small + mid + big) * inv_rms[:, None], mask=m_ok[:, None] & n_ok[None, :])


# Channels a tensor-core sum runs before it joins the FP32 one; see ``_norm_linear_rows_pieces_kernel``. More than
# one BLOCK_K: Triton folds a lone block's dot back into the running sum.
_PROMOTE_K = 128


def _on_tensor_cores(x: torch.Tensor) -> bool:
    return x.dtype == torch.bfloat16


def norm_linear_rows_(
    out: torch.Tensor,
    x: torch.Tensor,
    rows: torch.Tensor,
    norm_weight: torch.Tensor,
    linear_weight: torch.Tensor,
    eps: float = 1e-6,
    weight_bias: float = 1.0,
) -> None:
    """``out[rows, :N] = rms_norm(x[rows]) @ linear_weight.T`` in fp32, for ``linear_weight`` (N, K) and a single
    ``norm_weight`` (K,) row. The wide normed rows are never stored. No backward: CPU tensors and a weight that takes
    gradients run the torch reference."""
    if out.is_cpu or (torch.is_grad_enabled() and (norm_weight.requires_grad or linear_weight.requires_grad)):
        return norm_linear_rows_ref_(out, x, rows, norm_weight, linear_weight, eps, weight_bias)
    n, k = linear_weight.shape
    assert (
        x.stride(-1) == 1
        and out.stride(-1) == 1
        and norm_weight.numel() == k
        and x.shape[1] == k
        and out.shape[1] >= n
        and linear_weight.is_contiguous()
    )
    if not rows.numel():
        return
    # BLOCK_N covers the whole narrow output when N <= 64 (video/audio); SR video N=192 still fits two tiles.
    block_m, block_n, block_k = 32, min(64, triton.next_power_of_2(n)), 64
    grid = (triton.cdiv(rows.numel(), block_m), triton.cdiv(n, block_n))
    if _on_tensor_cores(x):
        folded = linear_weight.float() * (norm_weight.float().view(1, k) + weight_bias)
        _norm_linear_rows_pieces_kernel[grid](
            out,
            x,
            rows.contiguous(),
            fp32_to_bf16x3(folded),
            rows.numel(),
            x.stride(0),
            out.stride(0),
            n,
            k,
            eps,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            PROMOTE_K=_PROMOTE_K,
            num_warps=8,
        )
        return
    _norm_linear_rows_kernel[grid](
        out,
        x,
        rows.contiguous(),
        norm_weight.contiguous(),
        linear_weight,
        rows.numel(),
        x.stride(0),
        out.stride(0),
        n,
        k,
        eps,
        weight_bias,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=8,
    )


def norm_linear_rows_ref_(out, x, rows, norm_weight, linear_weight, eps=1e-6, weight_bias=1.0) -> None:
    xf = x.index_select(0, rows).float()
    inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    y = torch.nn.functional.linear(xf * inv * (norm_weight.float() + weight_bias), linear_weight.float())
    out.index_copy_(0, rows, y.to(out.dtype))
