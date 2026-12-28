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


def run_grouped_moe(x, ids, probs, gate_up, down, chunk_size, *, experts, fused_combine=False):
    n, heads, dim = x.shape
    step = chunk_size or max(n, 1)
    out = torch.empty_like(x)
    for i, (gu, dw) in enumerate(zip(gate_up.chunk(heads), down.chunk(heads))):
        for start in range(0, n, step):
            rows = slice(start, start + step)
            if fused_combine:
                # The backend combines rows using its own routing map in top-k order.
                out[rows, i] = experts(x[rows, i], ids[i, rows], probs[i, rows], gu, dw)
                continue
            # The reference accumulates each token's experts in ascending order.
            ordered, slots = ids[i, rows].int().sort(dim=-1)
            weights = probs[i, rows].gather(-1, slots)
            values, positions = experts(x[rows, i], ordered, weights, gu, dw)
            output = out[rows, i]
            _combine[(len(output),)](values, positions, weights, output, output.stride(0), dim, ordered.size(1), enable_fp_fusion=False)
            del values, positions
    return out


def get_grouped_moe():
    from lightx2v_platform.base.global_var import PLATFORM

    if PLATFORM == "metax_cuda":
        from lightx2v_platform.ops.moe.metax_cuda.grouped_moe import grouped_moe
    elif PLATFORM == "cambricon_mlu":
        from lightx2v_platform.ops.moe.cambricon_mlu.grouped_moe import grouped_moe
    else:
        raise ValueError(f"Grouped multi-head MoE is unavailable on {PLATFORM}")
    return grouped_moe
