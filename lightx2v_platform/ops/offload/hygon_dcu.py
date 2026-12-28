# SPDX-License-Identifier: Apache-2.0
"""Rank-private HIP host registrations for streamed BF16 weights."""

import ctypes
import mmap
import os

import psutil
import torch
from loguru import logger


def _load_hip():
    hip = ctypes.CDLL("libamdhip64.so")
    hip.hipHostRegister.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint)
    hip.hipHostRegister.restype = ctypes.c_int
    hip.hipHostUnregister.argtypes = (ctypes.c_void_p,)
    hip.hipHostUnregister.restype = ctypes.c_int
    hip.hipGetLastError.argtypes = ()
    hip.hipGetLastError.restype = ctypes.c_int
    return hip


class HygonHostCache:
    """Copy directly into independent mappings, never register a file-backed checkpoint view."""

    def __init__(self, device: torch.device, rank_bytes: int):
        self.device = device
        self._registered = {}
        self._hip = None
        self._enabled = False
        # Budget all local workers together and leave room for non-expert weights and activations.
        local_ranks = int(os.environ.get("LOCAL_WORLD_SIZE", torch.cuda.device_count() or 1))
        available = psutil.virtual_memory().available
        if rank_bytes * local_ranks > 0.85 * available:
            logger.warning(f"[magi2] skipping HIP registration: {rank_bytes * local_ranks / 2**30:.1f} GiB of experts, {available / 2**30:.1f} GiB available on this host")
            return
        try:
            self._hip = _load_hip()
            self._enabled = True
        except (OSError, AttributeError) as error:
            logger.warning(f"[magi2] HIP host registration unavailable: {error}")

    @property
    def registered_bytes(self) -> int:
        return sum(t.nbytes for t in self._registered.values())

    def materialize(self, source: torch.Tensor) -> torch.Tensor:
        """Return a contiguous tensor. Preserve earlier registrations if the driver hits a limit."""
        if not self._enabled or source.dtype != torch.bfloat16 or source.device.type != "cpu":
            return source.contiguous()
        size = source.nbytes
        if not size or size % mmap.PAGESIZE:
            return source.contiguous()
        try:
            # frombuffer retains the mapping for the storage lifetime, including reshaped views.
            mapping = mmap.mmap(-1, size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON)
            host = torch.frombuffer(mapping, dtype=source.dtype).view(source.shape)
            host.copy_(source)
            ptr = host.data_ptr()
            code = self._hip.hipHostRegister(ptr, size, 0)
            if code:
                self._hip.hipGetLastError()
                raise OSError(f"hipHostRegister({size} bytes) returned {code}")
        except (OSError, MemoryError, ctypes.ArgumentError) as error:
            self._enabled = False
            logger.warning(f"[magi2] using pageable memory for remaining experts: {error}")
            return source.contiguous()
        self._registered[ptr] = host
        return host

    def close(self) -> None:
        self._enabled = False
        if not self._registered:
            return
        torch.cuda.synchronize(self.device)
        for ptr in list(self._registered):
            code = self._hip.hipHostUnregister(ptr)
            if code:
                self._hip.hipGetLastError()
                logger.warning(f"[magi2] hipHostUnregister returned {code}, retaining mapping for retry")
                continue
            del self._registered[ptr]
