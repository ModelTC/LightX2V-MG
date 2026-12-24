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

"""The attention q/k prologue: per-head RMSNorm, the inverse modality permutation and RoPE in one pass."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"])
def _qk_norm_rope_kernel(
    x_ptr,
    perm_ptr,
    weight_ptr,
    cu_ptr,
    rope_ptr,
    out_ptr,
    rows,
    stride_t,
    stride_h,
    stride_rope,
    weight_bias,
    eps,
    H: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    HALF: tl.constexpr,
    HALF_P2: tl.constexpr,
    REST_P2: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """RMSNorm row ``x[perm[t], h]``, rotate its first ``2 * HALF`` features by token ``t``'s ``[sin | cos]`` row and
    store it as bf16 row ``(t, h)``. The row is loaded as its two rotated halves and the rest, each contiguous: a
    rotation partner indexed per feature is a gather, which MUSA serves one element at a time."""
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = row < rows
    token = row // H
    src_token = tl.load(perm_ptr + token, mask=mask, other=0)
    group = tl.zeros_like(src_token)
    for i in tl.static_range(1, G):
        group += (src_token >= tl.load(cu_ptr + i)).to(group.dtype)
    x_row = x_ptr + (src_token * stride_t + (row % H) * stride_h)[:, None]
    w_row = weight_ptr + group[:, None] * D
    o_row = out_ptr + row[:, None] * D
    h = tl.arange(0, HALF_P2)[None, :]
    h_mask = mask[:, None] & (h < HALF)
    x1 = tl.load(x_row + h, mask=h_mask, other=0.0).to(tl.float32)
    x2 = tl.load(x_row + HALF + h, mask=h_mask, other=0.0).to(tl.float32)
    sum_sq = tl.sum(x1 * x1, axis=1) + tl.sum(x2 * x2, axis=1)
    if REST_P2 > 0:
        r = 2 * HALF + tl.arange(0, REST_P2)[None, :]
        r_mask = mask[:, None] & (r < D)
        x3 = tl.load(x_row + r, mask=r_mask, other=0.0).to(tl.float32)
        sum_sq += tl.sum(x3 * x3, axis=1)
    inv_rms = tl.rsqrt(sum_sq / D + eps)[:, None]
    x1 = x1 * inv_rms * (tl.load(w_row + h, mask=h_mask, other=0.0) + weight_bias)
    x2 = x2 * inv_rms * (tl.load(w_row + HALF + h, mask=h_mask, other=0.0) + weight_bias)
    rope = rope_ptr + token[:, None] * stride_rope + h
    sin = tl.load(rope, mask=h_mask, other=0.0)
    cos = tl.load(rope + HALF, mask=h_mask, other=1.0)
    tl.store(o_row + h, (x1 * cos - x2 * sin).to(tl.bfloat16), mask=h_mask)
    tl.store(o_row + HALF + h, (x2 * cos + x1 * sin).to(tl.bfloat16), mask=h_mask)
    if REST_P2 > 0:
        x3 = x3 * inv_rms * (tl.load(w_row + r, mask=r_mask, other=0.0) + weight_bias)
        tl.store(o_row + r, x3.to(tl.bfloat16), mask=r_mask)


def _qk_norm_rope_meta(x, perm, weight, cu_group_sizes, weight_bias, eps, rope):
    return torch.empty(perm.shape[0], *x.shape[1:], dtype=torch.bfloat16, device=x.device)

def qk_norm_rope(
    x: torch.Tensor,
    perm: torch.Tensor,
    weight: torch.Tensor,
    cu_group_sizes: Optional[torch.Tensor],
    weight_bias: float,
    eps: float,
    rope: torch.Tensor,
) -> torch.Tensor:
    """``apply_rotary_emb_torch(rms_norm(x, weight + weight_bias)[perm], cos, sin).bfloat16()`` in one pass, one
    ``weight`` row (groups, head_dim) for every head of a token group (``rms_norm``'s ``cu_group_sizes``, over the
    rows of ``x``); ``x`` is ``(tokens, heads, head_dim)`` with unit last stride and ``rope`` holds ``[sin | cos]``
    per token."""
    _, heads, head_dim = x.shape
    weight = weight.view(-1, head_dim)
    assert x.stride(-1) == 1 and rope.stride(-1) == 1 and rope.shape[-1] <= head_dim
    assert weight.shape[0] == 1 or cu_group_sizes is not None
    out = _qk_norm_rope_meta(x, perm, weight, cu_group_sizes, weight_bias, eps, rope)
    rows = perm.shape[0] * heads
    half = rope.shape[-1] // 2
    rest = head_dim - 2 * half
    if rows:
        _qk_norm_rope_kernel[(triton.cdiv(rows, 32),)](
            x,
            perm,
            weight,
            perm if cu_group_sizes is None else cu_group_sizes,
            rope,
            out,
            rows,
            x.stride(0),
            x.stride(1),
            rope.stride(0),
            weight_bias,
            eps,
            H=heads,
            D=head_dim,
            G=weight.shape[0],
            HALF=half,
            HALF_P2=triton.next_power_of_2(max(half, 1)),
            REST_P2=triton.next_power_of_2(rest) if rest else 0,
            BLOCK=32,
            num_warps=8,
        )
    return out
