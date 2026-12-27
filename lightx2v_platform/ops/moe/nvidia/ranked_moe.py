# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
import triton
import triton.language as tl
from torch.utils.weak import WeakTensorKeyDictionary

from lightx2v_platform.ops.activation import SWIGLU7_ALPHA, SWIGLU7_LIMIT
from lightx2v_platform.ops.utils.staging import staging_buffer

from ..routed import ROUTE_NORM_EPS

try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language.nvidia.hopper import (
        fence_async_shared,
        mbarrier,
        tma,
        warpgroup_mma,
        warpgroup_mma_wait,
    )
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

    _HAS_GLUON = True
except ImportError:
    _HAS_GLUON = False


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


def split_bf16x3(w: torch.Tensor) -> torch.Tensor:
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
        return split_bf16x3(gate_fp32)
    try:
        ver = gate_fp32._version
    except RuntimeError:
        ver = 0
    key = (gate_fp32.data_ptr(), ver, tuple(gate_fp32.shape), gate_fp32.device)
    cached = _GATE_BF16X3_CACHE.get(gate_fp32)
    if cached is not None and cached[0] == key:
        return cached[1]
    gate3 = split_bf16x3(gate_fp32)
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


def route_tokens(
    tokens: torch.Tensor,
    gate3: torch.Tensor,
    expert_bias: torch.Tensor,
    top_k: int,
    route_scale: float,
    route_norm: bool,
    norm_eps: float = ROUTE_NORM_EPS,
    ids_dtype: torch.dtype = torch.int32,
):
    """Fused routing on tokens `[T, H, D]` bf16 and gate3 `[3, H*E, D]` bf16."""
    num_tokens, heads, dim = tokens.shape
    experts = gate3.shape[1] // heads
    tokens = tokens.contiguous()
    if dim % 64 or experts < 16 or (experts & (experts - 1)):
        return None
    ids = torch.empty((num_tokens * heads, top_k), dtype=ids_dtype, device=tokens.device)
    weights = torch.empty((num_tokens * heads, top_k), dtype=torch.float32, device=tokens.device)
    counts = torch.zeros((heads * experts,), dtype=torch.int32, device=tokens.device)
    ranks = torch.empty((num_tokens * heads, top_k), dtype=torch.int32, device=tokens.device)
    bt = 64
    _route_tokens_kernel[(heads, triton.cdiv(num_tokens, bt))](
        tokens,
        gate3,
        expert_bias,
        ids,
        weights,
        counts,
        ranks,
        num_tokens,
        heads,
        route_scale,
        norm_eps,
        D=dim,
        E=experts,
        TOP_K=top_k,
        NORM=route_norm and top_k > 1,
        BT=bt,
        BD=64,
        BLOCK_K=triton.next_power_of_2(top_k),
        GSTRIDE=gate3[0].numel(),
        num_warps=8,
    )
    return ids, weights, ranks, counts


@triton.jit
def _scatter_bf16_kernel(
    tok_ptr,
    ids_ptr,
    rank_ptr,
    off_ptr,
    a_ptr,
    pos_ptr,
    blk_e_ptr,
    n_rows,
    D: tl.constexpr,
    TOP_K: tl.constexpr,
    BM: tl.constexpr,
    R: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64) * R + tl.arange(0, R)
    rm = r < n_rows
    d = tl.arange(0, D)
    x = tl.load(tok_ptr + r[:, None] * D + d[None, :], mask=rm[:, None])
    for k in tl.static_range(TOP_K):
        e = tl.load(ids_ptr + r * TOP_K + k, mask=rm, other=0)
        rk = tl.load(rank_ptr + r * TOP_K + k, mask=rm, other=0)
        dest = tl.load(off_ptr + e, mask=rm, other=0) + rk
        tl.store(a_ptr + dest.to(tl.int64)[:, None] * D + d[None, :], x, mask=rm[:, None])
        tl.store(pos_ptr + r * TOP_K + k, dest, mask=rm)
        tl.store(blk_e_ptr + dest // BM, e.to(tl.int32), mask=rm & (rk % BM == 0))


@triton.jit
def _up_swiglu_bf16_ws_kernel(
    a_ptr,
    w_ptr,
    blk_e_ptr,
    npp_ptr,
    h_ptr,
    m_max,
    num_w_rows,
    alpha,
    limit,
    NUM_SMS: tl.constexpr,
    K: tl.constexpr,
    N2: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    TANH: tl.constexpr = False,
):
    start = tl.program_id(0)
    NT: tl.constexpr = N2 // BN
    tiles = (tl.load(npp_ptr) // BM) * NT
    ad = tl.make_tensor_descriptor(a_ptr, shape=[m_max, K], strides=[K, 1], block_shape=[BM, BK])
    wd = tl.make_tensor_descriptor(w_ptr, shape=[num_w_rows, K], strides=[K, 1], block_shape=[BN, BK])
    hd = tl.make_tensor_descriptor(h_ptr, shape=[m_max, N2 // 2], strides=[N2 // 2, 1], block_shape=[BM, BN // 2])
    for tile in tl.range(start, tiles, NUM_SMS, flatten=True, warp_specialize=True):
        pm = tile // NT
        pn = tile % NT
        e = tl.maximum(tl.load(blk_e_ptr + pm), 0)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for ki in range(K // BK):
            acc = tl.dot(ad.load([pm * BM, ki * BK]), wd.load([e * N2 + pn * BN, ki * BK]).T, acc)
        g, u = tl.split(tl.reshape(acc, (BM, BN // 2, 2)))
        g = tl.minimum(g, limit)
        u = tl.minimum(tl.maximum(u, -limit), limit)
        if TANH:
            half = 0.5 * g
            th = tl.inline_asm_elementwise(
                "tanh.approx.f32 $0, $1;",
                "=r,r",
                [alpha * half],
                dtype=tl.float32,
                is_pure=True,
                pack=1,
            )
            hv = (half * th + half) * (u + 1.0)
        else:
            hv = g * tl.sigmoid(alpha * g) * (u + 1.0)
        hd.store([pm * BM, pn * (BN // 2)], hv.to(h_ptr.dtype.element_ty))


@triton.jit
def _down_bf16_ws_kernel(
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
    tiles = (tl.load(npp_ptr) // BM) * NT
    hd = tl.make_tensor_descriptor(h_ptr, shape=[m_max, K], strides=[K, 1], block_shape=[BM, BK])
    wd = tl.make_tensor_descriptor(w_ptr, shape=[num_w_rows, K], strides=[K, 1], block_shape=[BN, BK])
    yd = tl.make_tensor_descriptor(y_ptr, shape=[m_max, N], strides=[N, 1], block_shape=[BM, BN])
    for tile in tl.range(start, tiles, NUM_SMS, flatten=True, warp_specialize=True):
        pm = tile // NT
        pn = tile % NT
        e = tl.maximum(tl.load(blk_e_ptr + pm), 0)
        acc = tl.zeros([BM, BN], dtype=tl.float32)
        for ki in range(K // BK):
            acc = tl.dot(hd.load([pm * BM, ki * BK]), wd.load([e * N + pn * BN, ki * BK]).T, acc)
        yd.store([pm * BM, pn * BN], acc.to(y_ptr.dtype.element_ty))


if _HAS_GLUON:

    @gluon.jit
    def _gl_up_load(
        a_desc,
        w_desc,
        blk_e_ptr,
        npp_ptr,
        a_smem,
        b_smem,
        a_ready,
        a_empty,
        b_ready,
        b_empty,
        NUM_SMS: gl.constexpr,
        N2: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N2 // BN
        bi = 0
        it = 0
        for pm in range(gl.program_id(0), nblk, NUM_SMS):
            mbarrier.wait(a_empty, (bi & 1) ^ 1)
            mbarrier.expect(a_ready, KT * a_desc.block_type.nbytes)
            for ki in gl.static_range(KT):
                tma.async_copy_global_to_shared(a_desc, [pm * BM, ki * BK], a_ready, a_smem.index(ki))
            e = gl.maximum(gl.load(blk_e_ptr + pm), 0)
            for pn in range(NT):
                for ki in gl.static_range(KT):
                    s = it % S
                    mbarrier.wait(b_empty.index(s), ((it // S) & 1) ^ 1)
                    mbarrier.expect(b_ready.index(s), w_desc.block_type.nbytes)
                    tma.async_copy_global_to_shared(
                        w_desc,
                        [e * N2 + pn * BN, ki * BK],
                        b_ready.index(s),
                        b_smem.index(s),
                    )
                    it += 1
            bi += 1

    @gluon.jit
    def _gl_up_mma(
        h_desc,
        npp_ptr,
        a_smem,
        b_smem,
        epi_smem,
        a_ready,
        a_empty,
        b_ready,
        b_empty,
        turn,
        alpha,
        limit,
        CID: gl.constexpr,
        NUM_SMS: gl.constexpr,
        N2: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        nblk = gl.load(npp_ptr) // BM
        NT: gl.constexpr = N2 // BN
        mma_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 16])
        epi = epi_smem.index(CID)
        bi = 0
        tc = 0
        for pm in range(gl.program_id(0), nblk, NUM_SMS):
            mbarrier.wait(a_ready, bi & 1)
            for pn in range(CID, NT, 2):
                it = (bi * NT + pn) * KT
                mbarrier.wait(turn.index(CID), tc & 1)
                acc = gl.zeros([BM, BN], gl.float32, mma_layout)
                for ki in gl.static_range(KT):
                    s = (it + ki) % S
                    mbarrier.wait(b_ready.index(s), ((it + ki) // S) & 1)
                    acc = warpgroup_mma(
                        a_smem.index(ki),
                        b_smem.index(s).permute((1, 0)),
                        acc,
                        is_async=True,
                    )
                    acc = warpgroup_mma_wait(1, deps=[acc])
                    if ki > 0:
                        mbarrier.arrive(b_empty.index((it + ki - 1) % S))
                mbarrier.arrive(turn.index(1 - CID))
                acc = warpgroup_mma_wait(0, deps=[acc])
                mbarrier.arrive(b_empty.index((it + KT - 1) % S))
                tc += 1
                g, u = gl.split(gl.reshape(acc, [BM, BN // 2, 2]))
                g = gl.minimum(g, limit)
                u = gl.minimum(gl.maximum(u, -limit), limit)
                half = 0.5 * g
                th = gl.inline_asm_elementwise(
                    "tanh.approx.f32 $0, $1;",
                    "=r,r",
                    [alpha * half],
                    dtype=gl.float32,
                    is_pure=True,
                    pack=1,
                )
                hv = ((half * th + half) * (u + 1.0)).to(gl.bfloat16)
                tma.store_wait(0)
                epi.store(hv)
                fence_async_shared()
                tma.async_copy_shared_to_global(h_desc, [pm * BM, pn * (BN // 2)], epi)
            mbarrier.arrive(a_empty)
            bi += 1
        tma.store_wait(0)

    @gluon.jit
    def _gl_up_swiglu_kernel(
        a_desc,
        w_desc,
        h_desc,
        blk_e_ptr,
        npp_ptr,
        alpha,
        limit,
        NUM_SMS: gl.constexpr,
        N2: gl.constexpr,
        BM: gl.constexpr,
        BN: gl.constexpr,
        BK: gl.constexpr,
        KT: gl.constexpr,
        S: gl.constexpr,
    ):
        a_smem = gl.allocate_shared_memory(gl.bfloat16, [KT, BM, BK], a_desc.layout)
        b_smem = gl.allocate_shared_memory(gl.bfloat16, [S, BN, BK], w_desc.layout)
        epi_smem = gl.allocate_shared_memory(gl.bfloat16, [2, BM, BN // 2], h_desc.layout)
        a_ready = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        a_empty = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
        b_ready = gl.allocate_shared_memory(gl.int64, [S, 1], mbarrier.MBarrierLayout())
        b_empty = gl.allocate_shared_memory(gl.int64, [S, 1], mbarrier.MBarrierLayout())
        turn = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
        mbarrier.init(a_ready, count=1)
        mbarrier.init(a_empty, count=2)
        for i in gl.static_range(2):
            mbarrier.init(turn.index(i), count=1)
        for i in gl.static_range(S):
            mbarrier.init(b_ready.index(i), count=1)
            mbarrier.init(b_empty.index(i), count=1)
        mbarrier.arrive(turn.index(0))
        gl.warp_specialize(
            [
                (_gl_up_mma, (h_desc, npp_ptr, a_smem, b_smem, epi_smem, a_ready, a_empty, b_ready, b_empty, turn, alpha, limit, 0, NUM_SMS, N2, BM, BN, KT, S)),
                (_gl_up_mma, (h_desc, npp_ptr, a_smem, b_smem, epi_smem, a_ready, a_empty, b_ready, b_empty, turn, alpha, limit, 1, NUM_SMS, N2, BM, BN, KT, S)),
                (_gl_up_load, (a_desc, w_desc, blk_e_ptr, npp_ptr, a_smem, b_smem, a_ready, a_empty, b_ready, b_empty, NUM_SMS, N2, BM, BN, BK, KT, S)),
            ],
            [4, 1],
            [232, 40],
        )


def _gluon_up(a, w13, blk_e, npp, h, alpha, limit, bm, num_sms):
    k, n2 = a.shape[1], w13.shape[1]
    stages = 4 if k > 256 else _GL_STAGES
    lay = gl.NVMMASharedLayout.get_default_for
    ad = TensorDescriptor.from_tensor(a, [bm, _GL_BK], lay([bm, _GL_BK], gl.bfloat16))
    wd = TensorDescriptor.from_tensor(w13.view(-1, k), [_GL_BN, _GL_BK], lay([_GL_BN, _GL_BK], gl.bfloat16))
    hd = TensorDescriptor.from_tensor(h, [bm, _GL_BN // 2], lay([bm, _GL_BN // 2], gl.bfloat16))
    _gl_up_swiglu_kernel[(num_sms,)](
        ad,
        wd,
        hd,
        blk_e,
        npp,
        alpha,
        limit,
        NUM_SMS=num_sms,
        N2=n2,
        BM=bm,
        BN=_GL_BN,
        BK=_GL_BK,
        KT=k // _GL_BK,
        S=stages,
        num_warps=4,
    )


def supports_ranked_moe(device: torch.device, head_dim: int, intermediate_size: int) -> bool:
    if device.type != "cuda" or torch.version.cuda is None or head_dim not in (64, 128, 256, 512) or intermediate_size % 128:
        return False
    major = torch.cuda.get_device_capability(device)[0]
    return (major == 9 and _HAS_GLUON) or major == 10


def ranked_moe_bf16(
    tokens: torch.Tensor,
    topk_ids: torch.Tensor,
    ranks: torch.Tensor,
    counts: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    alpha: float = SWIGLU7_ALPHA,
    limit: float = SWIGLU7_LIMIT,
    bm: int = 128,
    dn_bn: int = 256,
    dn_bk: int = 64,
    dn_cfg: tuple[int, int] = (8, 3),
) -> torch.Tensor:
    dev = tokens.device
    num_sms = _ensure_triton_allocator(dev)
    n, d = tokens.shape
    top_k = topk_ids.shape[1]
    num_experts = counts.numel()
    m_max = triton.cdiv(n * top_k + num_experts * (bm - 1), bm) * bm
    off = staging_buffer(("moe_off", dev.index), (num_experts,), torch.int32, dev)
    npp = staging_buffer(("moe_npp", dev.index), (1,), torch.int32, dev)
    _align_scan_kernel[(1,)](counts, off, npp, num_experts, BM=bm, BLOCK=triton.next_power_of_2(num_experts), num_warps=8)
    a = staging_buffer(("moe_a", dev.index), (m_max, d), torch.bfloat16, dev)
    pos = staging_buffer(("moe_pos", dev.index), (n * top_k,), torch.int32, dev)
    blk_e = staging_buffer(("moe_blke", dev.index), (m_max // bm,), torch.int32, dev)
    r_rows = 16
    _scatter_bf16_kernel[(triton.cdiv(n, r_rows),)](
        tokens.contiguous(),
        topk_ids,
        ranks,
        off,
        a,
        pos,
        blk_e,
        n,
        D=d,
        TOP_K=top_k,
        BM=bm,
        R=r_rows,
        num_warps=4,
    )

    n2, inter = w13.shape[1], w13.shape[1] // 2
    h = staging_buffer(("moe_h", dev.index), (m_max, inter), torch.bfloat16, dev)
    major = torch.cuda.get_device_capability(dev)[0]
    if major == 9 and _gluon_up_ok(a, w13, bm, _HAS_GLUON):
        _gluon_up(a, w13.contiguous(), blk_e, npp, h, alpha, limit, bm, num_sms)
        down_kernel, down_cfg = _down_bf16_kernel, dn_cfg
    elif major == 10:
        _up_swiglu_bf16_ws_kernel[(num_sms,)](
            a,
            w13,
            blk_e,
            npp,
            h,
            m_max,
            w13.shape[0] * n2,
            alpha,
            limit,
            NUM_SMS=num_sms,
            K=d,
            N2=n2,
            BM=bm,
            BN=256,
            BK=min(64, d),
            TANH=True,
            num_warps=4,
            num_stages=4,
        )
        down_kernel, down_cfg = _down_bf16_ws_kernel, (4, 3)
    else:
        raise ValueError("ranked_moe_bf16 requires sm90 with Gluon or sm100")

    y = staging_buffer(("moe_y", dev.index), (m_max, d), torch.bfloat16, dev)
    down_kernel[(num_sms,)](
        h,
        w2,
        blk_e,
        npp,
        y,
        m_max,
        w2.shape[0] * d,
        NUM_SMS=num_sms,
        K=inter,
        N=d,
        BM=bm,
        BN=min(dn_bn, d),
        BK=dn_bk,
        num_warps=down_cfg[0],
        num_stages=down_cfg[1],
    )
    out = torch.empty((n, d), dtype=tokens.dtype, device=dev)
    _combine_kernel[(n,)](y, pos, topk_weights.float().contiguous(), out, D=d, TOP_K=top_k)
    return out


def ranked_moe(tokens, gate, expert_bias, w13, w2, top_k, route_scale, route_norm, score_func):
    head_dim = tokens.shape[2]
    if tokens.dtype != torch.bfloat16 or score_func != "sigmoid" or not supports_ranked_moe(tokens.device, head_dim, w13.shape[1] // 2):
        return None
    routed = route_tokens(tokens, get_gate_bf16x3(gate), expert_bias, top_k, route_scale, route_norm)
    if routed is None:
        return None
    ids, weights, ranks, counts = routed
    return ranked_moe_bf16(tokens.reshape(-1, head_dim), ids, ranks, counts, weights, w13.bfloat16(), w2.bfloat16()).view_as(tokens)
