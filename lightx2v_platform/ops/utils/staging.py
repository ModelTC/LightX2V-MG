# SPDX-License-Identifier: Apache-2.0
import torch

_BUFFERS = {}


def stage_tensor(stream, name, source, capacity):
    # The next copy on this stream follows the kernel consuming the previous tile.
    buffers = _BUFFERS.setdefault(stream, {})
    buf = buffers.get(name)
    if buf is None or buf.numel() < capacity or buf.dtype != source.dtype:
        buf = torch.empty(capacity, dtype=source.dtype, device=stream.device)
        buffers[name] = buf
    return buf[: source.numel()].copy_(source, non_blocking=True)


def clear_staging_buffers(stream):
    _BUFFERS.pop(stream, None)
