# SPDX-License-Identifier: Apache-2.0
from math import prod

import torch

_BUFFERS = {}


def staging_buffer(key, shape, dtype, device):
    buf = _BUFFERS.get(key)
    needed = prod(shape)
    if buf is None or buf.numel() < needed or buf.dtype != dtype or buf.device != device:
        buf = torch.empty(needed, dtype=dtype, device=device)
        _BUFFERS[key] = buf
    return buf[:needed].view(shape)


def clear_staging_buffers(stream):
    for key in tuple(_BUFFERS):
        if key[1] == stream:
            del _BUFFERS[key]
