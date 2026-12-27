# SPDX-License-Identifier: Apache-2.0
"""Chunked expert routing and FP32 combination for multi-head MoE."""

import torch
import triton
import triton.language as tl


@triton.jit
def _combine(X, positions, weights, Y, stride: tl.constexpr, D: tl.constexpr, TOP_K: tl.constexpr):
    i = tl.program_id(0)
    j = tl.arange(0, D)
    out = tl.full([D], 0.0, tl.float32)
    for k in tl.static_range(TOP_K):
        pos = i * TOP_K + k if positions is None else tl.load(positions + i * TOP_K + k).to(tl.int64)
        weight = tl.load(weights + i * TOP_K + k)
        out += tl.load(X + pos * D + j).to(tl.float32) * weight
    tl.store(Y + i * stride + j, out)


def run_grouped_moe(x, ids, probs, gate_up, down, chunk_size, *, experts):
    n, heads, dim = x.shape
    step = chunk_size or max(n, 1)
    out = torch.empty_like(x)
    for i, (gu, dw) in enumerate(zip(gate_up.chunk(heads), down.chunk(heads))):
        for start in range(0, n, step):
            rows = slice(start, start + step)
            # The reference accumulates each token's experts in ascending order.
            ordered, slots = ids[i, rows].int().sort(dim=-1)
            weights = probs[i, rows].gather(-1, slots)
            values, positions = experts(x[rows, i], ordered, weights, gu, dw)
            output = out[rows, i]
            _combine[(len(output),)](values, positions, weights, output, output.stride(0), dim, ordered.size(1), enable_fp_fusion=False)
    return out
