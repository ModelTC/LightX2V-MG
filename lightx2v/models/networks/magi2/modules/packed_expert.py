# SPDX-License-Identifier: Apache-2.0
"""Lossless transfer of offloaded MAGI-2 BF16 experts."""

import numpy as np
import torch

# Per tile, two BF16 words become two sign/mantissa bytes and a shared exponent byte.
TILE = 128 * 1024**2
BASE = 109


def encode_tile(source, payload):
    words = source.view(torch.int16).numpy().view(np.uint16)
    n = words.size
    codes = payload.numpy()
    half = n // 2
    exponent = (words >> 7).astype(np.uint8) - BASE
    escapes = np.flatnonzero(exponent >= 15).astype(np.int32)
    if len(escapes) > n // 128:
        return (source if source.is_pinned() else source.pin_memory(),)
    exponent[escapes] = 15
    codes[:n] = (words & 127) | ((words >> 8) & 128)
    codes[n:] = exponent[:half] | (exponent[half:] << 4)
    values = words[escapes].view(np.int16)
    return payload, torch.from_numpy(escapes).pin_memory(), torch.from_numpy(values).pin_memory()


class PackedExpert:
    """Pinned source for a full-sized BF16 tensor in an offload slot."""

    def __init__(self, shape, payloads=None):
        self.shape = shape
        self.dtype = torch.bfloat16
        self.chunks = []
        if payloads is None:
            payloads = [torch.empty(3 * TILE // 2, dtype=torch.uint8, pin_memory=True) for _ in range(shape.numel() // TILE)]
        self.payloads = payloads

    def encode(self, tensor):
        if tensor.shape != self.shape or tensor.dtype != self.dtype or not tensor.is_contiguous() or tensor.numel() % TILE:
            raise ValueError("Expected a contiguous BF16 expert with a whole number of tiles")
        self.chunks = [encode_tile(x, y) for x, y in zip(tensor.view(-1).split(TILE), self.payloads, strict=True)]
        del self.payloads
        return self

    @property
    def nbytes(self):
        return sum(t.nbytes for chunk in self.chunks for t in chunk)

    def copy_to(self, target):
        from lightx2v_platform.ops.offload import get_expert_unpacker

        decode = get_expert_unpacker(target.device)
        for blob, dst in zip(self.chunks, target.view(-1).split(TILE), strict=True):
            if len(blob) == 1:
                dst.copy_(blob[0], non_blocking=True)
            else:
                decode(blob, dst.view(torch.int16))
