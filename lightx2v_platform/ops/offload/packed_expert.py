# SPDX-License-Identifier: Apache-2.0
import triton
import triton.language as tl

from lightx2v_platform.ops.offload.template import TorchBlockOffload
from lightx2v_platform.ops.utils.staging import staging_buffer


@triton.jit
def _expand_expert(src, dst, half: tl.constexpr, block: tl.constexpr):
    for i in range(tl.program_id(0), half // block, tl.num_programs(0)):
        offs = i * block + tl.arange(0, block)
        a = tl.load(src + offs).to(tl.int32)
        b = tl.load(src + half + offs).to(tl.int32)
        e = tl.load(src + 2 * half + offs).to(tl.int32)
        lo = ((a & 128) << 8) | (a & 127) | (((e & 15) + 109) << 7)
        hi = ((b & 128) << 8) | (b & 127) | (((e >> 4) + 109) << 7)
        tl.store(dst + offs, lo.to(tl.int16))
        tl.store(dst + half + offs, hi.to(tl.int16))


@triton.jit
def _restore_exceptions(indices, values, dst, count, block: tl.constexpr):
    for i in range(tl.program_id(0), tl.cdiv(count, block), tl.num_programs(0)):
        offs = i * block + tl.arange(0, block)
        valid = offs < count
        index = tl.load(indices + offs, valid, 0)
        val = tl.load(values + offs, valid, 0)
        tl.store(dst + index, val, valid)


def unpack_expert(blob, dst):
    stream = TorchBlockOffload.device_module(dst.device).current_stream(dst.device)
    p, ix, val = blob
    half = p.numel() // 3
    buf = staging_buffer(("expert_payload", stream), p.shape, p.dtype, dst.device)
    buf.copy_(p, non_blocking=True)
    if dst.device.type == "mlu":
        from torch_mlu_ops.triton.utils import get_total_core_num

        cores = get_total_core_num()
        _expand_expert[(cores,)](buf, dst, half, 8192, num_warps=1, num_stages=2)
    else:
        _expand_expert[(half // 1024,)](buf, dst, half, 1024)
    if ix.numel():
        ids = staging_buffer(("expert_indices", stream), (dst.numel() // 128,), ix.dtype, dst.device)[: ix.numel()]
        values = staging_buffer(("expert_values", stream), (dst.numel() // 128,), val.dtype, dst.device)[: val.numel()]
        ids.copy_(ix, non_blocking=True)
        values.copy_(val, non_blocking=True)
        grid = triton.cdiv(ix.numel(), 256)
        if dst.device.type == "mlu":
            _restore_exceptions[(min(cores, grid),)](ids, values, dst, ix.numel(), 256, num_warps=1, num_stages=1)
        else:
            _restore_exceptions[(grid,)](ids, values, dst, ix.numel(), 256)
