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

"""The accelerator MAGI-2 runs on: Moore Threads MUSA."""

import ctypes
from functools import cached_property
from typing import Optional

import torch


class MusaPlatform:
    """Device facts the code branches on; any other attribute forwards to ``torch.musa``
    (``PLATFORM.synchronize()``, ``PLATFORM.Stream``, ``PLATFORM.memory_allocated()``...)."""

    device_type = "musa"
    dist_backend = "mccl"
    # MUSA pins with high-order pages. After many requests the host's free memory is fragmented and the offloaded
    # weights, pinned themselves, cannot be migrated: pinning 30s 1080p frames spent over 10 minutes in kernel
    # compaction (or failed as out of memory), and the group's other ranks died of MUSA's ~400 s kernel timeout.
    pin_host_buffers = False
    # MUDNN convolves only channels-last: weights in another layout cost every conv a transpose.
    conv_channels_last = True

    @cached_property
    def _torch_musa(self):
        import torch_musa  # noqa: F401  registers torch.musa and the "musa" device type

        return torch.musa

    def device(self, index: Optional[int] = None) -> torch.device:
        return torch.device(self.device_type, self.current_device() if index is None else index)

    @cached_property
    def _musart(self) -> ctypes.CDLL:
        return ctypes.CDLL("libmusart.so")

    def host_register(self, ptr: int, nbytes: int) -> None:
        """Page-lock ``nbytes`` of host memory at ``ptr`` in place."""
        # torch_musa reports memory registered before its device context exists as unpinned.
        self.current_stream()
        err = self._musart.musaHostRegister(ctypes.c_void_p(ptr), ctypes.c_size_t(nbytes), 0)
        if err != 0:
            # A refused call also sets the runtime's last error, which the next kernel's launch check would raise.
            self._musart.musaGetLastError()
            raise RuntimeError(f"musaHostRegister failed with error {err}")

    def host_unregister(self, ptr: int) -> None:
        self._musart.musaHostUnregister(ctypes.c_void_p(ptr))

    def host_empty_cache(self) -> None:
        """Return the freed blocks of torch's pinned host cache to the OS."""
        import torch_musa

        torch_musa._MUSAC._host_emptyCache()

    def __getattr__(self, name: str):
        return getattr(self._torch_musa, name)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.device_type})"


PLATFORM = MusaPlatform()
