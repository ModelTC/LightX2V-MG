# S5000 optimization contributions: SenseCore.
"""TurboVAE C-axis RMSNorm, activation, temporal padding and BF16 upsampling."""

import torch
import triton
import triton.language as tl


@triton.jit(
    do_not_specialize=["S", "HW"],
    do_not_specialize_on_alignment=["S", "HW"],
)
def _norm(
    X,
    Y,
    S,
    C: tl.constexpr,
    EPS: tl.constexpr,
    BC: tl.constexpr,
    BS: tl.constexpr,
    ACT: tl.constexpr,
    CHANNEL_LAST: tl.constexpr,
    OUT_LAST: tl.constexpr,
    HW,
    PAD: tl.constexpr,
):
    s = tl.program_id(0) * BS + tl.arange(0, BS)
    c = tl.arange(0, BC)
    batch = tl.program_id(1).to(tl.int64)
    if CHANNEL_LAST:
        off = batch * C * S + s[None, :].to(tl.int64) * C + c[:, None]
    else:
        off = batch * C * S + c[:, None].to(tl.int64) * S + s[None, :]
    x = tl.load(X + off, (c[:, None] < C) & (s[None, :] < S), 0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / C
    y = (x * tl.rsqrt(var[None, :] + EPS)).to(Y.dtype.element_ty).to(tl.float32)
    if ACT == 1:
        sigmoid = (1.0 / (1.0 + tl.exp(-y))).to(Y.dtype.element_ty).to(tl.float32)
        y = y * sigmoid
    elif ACT == 2:
        y = tl.maximum(y, 0.0)
    os = S.to(tl.int64) + 2 * PAD * HW
    if OUT_LAST:
        out = batch * (C * os) + (s[None, :].to(tl.int64) + PAD * HW) * C + c[:, None]
        delta = HW.to(tl.int64) * C
    else:
        out = batch * (C * os) + c[:, None].to(tl.int64) * os + s[None, :] + PAD * HW
        delta = HW
    tl.store(Y + out, y, (c[:, None] < C) & (s[None, :] < S))
    if PAD == 1:
        tl.store(Y + out - delta, y, (c[:, None] < C) & (s[None, :] < HW))
        tl.store(
            Y + out + delta,
            y,
            (c[:, None] < C) & (s[None, :] >= S - HW) & (s[None, :] < S),
        )


def fused_norm(x, eps=1e-8, act=0, bs=None, warps=4, out_last=None, pad=0):
    assert x.ndim == 5 and x.dtype in (torch.bfloat16, torch.float32)
    cl = x.is_contiguous(memory_format=torch.channels_last_3d)
    assert cl or x.is_contiguous(), (x.shape, x.stride())
    if out_last is None:
        out_last = cl
    fmt = torch.channels_last_3d if out_last else torch.contiguous_format
    n, c, t, h, w = x.shape
    s = t * h * w
    assert pad in (0, 1)
    y = torch.empty(
        (n, c, t + 2 * pad, h, w), device=x.device, dtype=x.dtype, memory_format=fmt
    )
    if bs is None:
        bs = 32 if c >= 256 else (64 if c >= 128 else 128)
    _norm[(triton.cdiv(s, bs), n)](
        x,
        y,
        s,
        c,
        eps,
        triton.next_power_of_2(c),
        bs,
        act,
        cl,
        out_last,
        h * w,
        pad,
        num_warps=warps,
        enable_fp_fusion=False,
    )
    return y


@triton.jit(
    do_not_specialize=["H", "W", "SN", "SC", "SH", "SW"],
    do_not_specialize_on_alignment=["H", "W", "SN", "SC", "SH", "SW"],
)
def _up2(
    X,
    Y,
    C: tl.constexpr,
    H,
    W,
    SN,
    SC,
    SH,
    SW,
    B: tl.constexpr,
    UNIT_C: tl.constexpr,
):
    # One output row per grid row avoids per-element division by dynamic W.
    i = tl.program_id(0) * B + tl.arange(0, B)
    oh = tl.program_id(1).to(tl.int64)
    n = tl.program_id(2).to(tl.int64)
    c = i % C
    ow = i // C
    # Layout class is fixed; dimension-dependent strides remain runtime values.
    if UNIT_C:
        channel = c
    else:
        channel = c.to(tl.int64) * SC
    src = n * SN + channel + (oh // 2) * SH + (ow // 2).to(tl.int64) * SW
    value = tl.load(X + src, i < C * W * 2, 0)
    dst = ((n * H * 2 + oh) * W * 2) * C + i
    tl.store(Y + dst, value, i < C * W * 2)


def upsample2x(x):
    n, c, h, w = x.shape
    y = torch.empty(
        (n, c, h * 2, w * 2),
        device=x.device,
        dtype=x.dtype,
        memory_format=torch.channels_last,
    )
    _up2[(triton.cdiv(c * w * 2, 4096), h * 2, n)](
        x, y, c, h, w, *x.stride(), 4096, x.stride(1) == 1, num_warps=4
    )
    return y


@triton.jit(
    do_not_specialize=["T", "H", "W", "SN", "SC", "ST", "SH", "SW"],
    do_not_specialize_on_alignment=["T", "H", "W", "SN", "SC", "ST", "SH", "SW"],
)
def _temporal_up2(
    X, Y, C: tl.constexpr, T, H, W,
    FIRST: tl.constexpr, SN, SC, ST,
    SH, SW, BLOCK: tl.constexpr, UNIT_C: tl.constexpr,
):
    # Keep spatial row and temporal frame in grid coordinates.
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    h = tl.program_id(1).to(tl.int64)
    nt = tl.program_id(2).to(tl.int64)
    batch = nt // (2 * T - FIRST)
    frame = nt % (2 * T - FIRST) + FIRST
    c = i % C
    w = i // C
    channel = (frame % 2) * C + c
    if not UNIT_C:
        channel = channel * SC
    src = batch * SN + channel + (frame // 2) * ST + h * SH + w.to(tl.int64) * SW
    value = tl.load(X + src, i < C * W, 0)
    dst = ((nt * H + h) * 4 * W + w.to(tl.int64) * 2) * C + c
    # Read each BF16 value once; write its four nearest-exact spatial copies.
    tl.store(Y + dst, value, i < C * W)
    tl.store(Y + dst + C, value, i < C * W)
    tl.store(Y + dst + 2 * W * C, value, i < C * W)
    tl.store(Y + dst + 2 * W * C + C, value, i < C * W)


def temporal_upsample2x(x, is_first_chunk):
    n, c2, t, h, w = x.shape
    c = c2 // 2
    first = int(bool(is_first_chunk))
    frames = n * (2 * t - first)
    y = torch.empty(
        (frames, c, 2 * h, 2 * w), device=x.device, dtype=x.dtype,
        memory_format=torch.channels_last,
    )
    _temporal_up2[(triton.cdiv(c * w, 1024), h, frames)](
        x, y, c, t, h, w, first, *x.stride(), 1024, x.stride(1) == 1, num_warps=4,
    )
    return y
