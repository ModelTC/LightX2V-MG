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

"""Page-locked host memory at the size asked for.

``Tensor.pin_memory()`` and ``torch.empty(..., pin_memory=True)`` take their blocks from torch's host cache, which
rounds every block up to a power of two: SR's 12.5 GiB of bf16 weights take 16.8 GiB pinned, Qwen3.5-27B's 2.4 GiB
embedding table 4 GiB. Long-lived pinned tensors (roundtrip backups) are mmap'ed here and page-locked in place
instead, and unlocked and unmapped when the last tensor viewing them is freed. Per-request staging buffers should
keep using torch's cache, which reuses its blocks.
"""

from __future__ import annotations

import ctypes
import mmap
from collections.abc import Sequence

import torch

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.common.logger import logger

_ALIGN_BYTES = 64


class _Mapping(mmap.mmap):
    """An mmap that unlocks its pages before it is unmapped. ``torch.frombuffer`` tensors keep it alive, so it goes
    when the last of them does; it must never be closed by hand, which would unmap it under them."""

    addr = 0

    def __del__(self) -> None:
        if self.addr:
            PLATFORM.host_unregister(self.addr)


def pinned_empty(numel: int, dtype: torch.dtype) -> torch.Tensor:
    """An uninitialized flat tensor in page-locked memory of exactly ``numel`` elements (rounded to whole pages).
    Pages are locked only when the accelerator is available."""
    nbytes = numel * dtype.itemsize
    if nbytes == 0:
        return torch.empty(0, dtype=dtype)
    mapping = _Mapping(-1, nbytes, flags=mmap.MAP_PRIVATE)
    flat = torch.frombuffer(mapping, dtype=torch.uint8).view(dtype)
    if PLATFORM.is_available():
        PLATFORM.host_register(flat.data_ptr(), nbytes)
        mapping.addr = flat.data_ptr()
    return flat


def pin_tensors(tensors: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    """Page-locked copies of ``tensors``, packed at their size into one :func:`pinned_empty` buffer per dtype.

    Values, shapes and strides (dense, as ``empty_like``) are kept. A tensor that is not on the CPU, already pinned
    or empty is returned as is, and one listed twice is copied once.
    """
    todo: dict[int, torch.Tensor] = {}
    for t in tensors:
        if t.device.type == "cpu" and t.numel() and not t.is_pinned():
            todo.setdefault(id(t), t)
    by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
    for t in todo.values():
        by_dtype.setdefault(t.dtype, []).append(t)

    pinned: dict[int, torch.Tensor] = {}
    for dtype, group in by_dtype.items():
        align = max(1, _ALIGN_BYTES // dtype.itemsize)
        offsets, total = [], 0
        for t in group:
            offsets.append(total)
            total += -(-t.numel() // align) * align
        flat = pinned_empty(total, dtype)
        for t, offset in zip(group, offsets):
            stride = torch.empty_like(t, device="meta").stride()
            view = flat.as_strided(t.shape, stride, offset)
            view.copy_(t)
            pinned[id(t)] = view
    if pinned:
        nbytes = sum(t.numel() * t.element_size() for t in todo.values())
        logger.info(f"[pinned_host] pinned {len(pinned)} tensors ({nbytes / 2**30:.2f} GiB) in {len(by_dtype)} buffers")
    return [pinned.get(id(t), t) for t in tensors]


def release_host_caches() -> None:
    """Return freed buffers to the OS: torch keeps freed pinned blocks for reuse and glibc keeps freed sub-32 MiB
    chunks in its heap. A TP8 Qwen3.5-27B rank held ~8 GiB of each after moving its shard to the GPU."""
    PLATFORM.host_empty_cache()
    trim_host_heap()


def trim_host_heap() -> None:
    """Return the chunks glibc keeps in its heap once freed to the OS; torch's pinned host cache keeps its blocks."""
    ctypes.CDLL("libc.so.6").malloc_trim(0)
