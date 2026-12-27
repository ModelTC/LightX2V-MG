# SPDX-License-Identifier: Apache-2.0
"""Grouped MAGI-2 experts on Hopper, with native [gate; up] checkpoint rows."""

from functools import partial

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from triton.tools.tensor_descriptor import TensorDescriptor

from .grouped_moe import run_grouped_moe


@triton.jit
def _gate_up_swiglu(X, W, Y, rows, starts, experts, E: tl.constexpr, D: tl.constexpr, H: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    tile = tl.program_id(0) // (H // BN)
    col = tl.program_id(0) % (H // BN) * BN
    expert = tl.load(experts + tile)
    if expert >= E:
        return
    row = tl.load(rows + expert) + (tile - tl.load(starts + expert)) * BM
    end = tl.load(rows + expert + 1)
    base = expert * (2 * H) + col
    gate = tl.zeros((BM, BN), tl.float32)
    up = tl.zeros((BM, BN), tl.float32)
    for k in range(D // BK):
        x = X.load([row, k * BK])
        gate = tl.dot(x, tl.trans(W.load([base, k * BK])), gate)
        up = tl.dot(x, tl.trans(W.load([base + H, k * BK])), up)
    # Both linear layers round to BF16 before the FP32 activation.
    g = tl.minimum(gate.to(tl.bfloat16).to(tl.float32), 7.0)
    u = tl.clamp(up.to(tl.bfloat16).to(tl.float32), -7.0, 7.0)
    sigmoid = tl.div_rn(1.0, 1.0 + libdevice.exp(-1.702 * g))
    i = (row + tl.arange(0, BM)).to(tl.int64)
    j = col + tl.arange(0, BN)
    tl.store(Y + i[:, None] * H + j[None, :], g * sigmoid * (u + 1.0), mask=i[:, None] < end)


def _project(x, gate_up, offsets):
    bm, bn, bk = 128, 128, 64
    n, dim = x.shape
    num_experts, width, _ = gate_up.shape
    mid = width // 2
    # Tile each expert independently. Bound the launch without reading counts back to the CPU.
    rows = torch.nn.functional.pad(offsets, (1, 0))
    ends = ((rows.diff() + bm - 1) // bm).cumsum(0, dtype=torch.int32)
    tiles = triton.cdiv(n, bm) + num_experts - 1
    experts = torch.searchsorted(ends, torch.arange(tiles, device=x.device, dtype=torch.int32), right=True, out_int32=True)
    starts = torch.nn.functional.pad(ends, (1, 0))
    a = TensorDescriptor.from_tensor(x, [bm, bk])
    w = TensorDescriptor.from_tensor(gate_up.flatten(0, 1), [bn, bk])
    hidden = x.new_empty((n, mid))
    _gate_up_swiglu[(tiles * (mid // bn),)](a, w, hidden, rows, starts, experts, num_experts, dim, mid, bm, bn, bk, num_warps=8, num_stages=3, enable_fp_fusion=False)
    return hidden


def _experts(x, ids, weights, gate_up, down):
    top_k = ids.size(1)
    grouped, perm = ids.flatten().sort(stable=True)
    offsets = torch.searchsorted(grouped, torch.arange(len(gate_up), dtype=torch.int32, device=x.device), right=True, out_int32=True)
    hidden = _project(x.index_select(0, perm // top_k), gate_up, offsets)
    routed = torch._grouped_mm(hidden, down.transpose(1, 2), offs=offsets)
    positions = torch.empty_like(grouped)
    positions.scatter_(0, perm, torch.arange(perm.numel(), device=x.device, dtype=torch.int32))
    return routed, positions


grouped_moe = partial(run_grouped_moe, experts=_experts)
