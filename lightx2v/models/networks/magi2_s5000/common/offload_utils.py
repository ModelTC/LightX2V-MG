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

"""Roundtrip CPU<->GPU offload utilities.

Modules keep the host original of every tensor they move to the device and hand
it back on the way out instead of copying GPU weights back to CPU. Both moves run
through ``_apply``, so a submodule that places its own tensors still sees them.
After each load the recorded originals are pinned at their size, so later loads
copy asynchronously; tensors a submodule placed itself are never recorded, hence
never pinned twice. SimpleFSDP models keep tensor identities stable and reuse their
first local-shard host snapshot instead. Non-module wrappers keep a persistent
pinned CPU backup and restore ``param.data`` pointers.
"""

from __future__ import annotations

import contextlib
from enum import Enum
from typing import Any, Generator

import torch
from torch.utils.weak import WeakIdKeyDictionary

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.common.logger import logger

from .module_state_backup import ModuleStateBackup, ModuleStateUtils
from .pinned_host import pin_tensors, release_host_caches


class OffloadMode(str, Enum):
    """Component offload strategy: where model weights reside between compute phases."""

    CPU = "cpu"
    GPU = "gpu"
    ROUNDTRIP = "roundtrip"
    NONE = "none"

    def resolve_device(self, gpu_device: str | torch.device) -> str:
        """Return *gpu_device* for GPU/NONE modes, \"cpu\" otherwise."""
        if self in (OffloadMode.GPU, OffloadMode.NONE):
            return str(gpu_device)
        return "cpu"


_BACKUP_ATTR = "_roundtrip_cpu_backup"


def _pin_backup(backup: ModuleStateBackup) -> ModuleStateBackup:
    """Pin the backup's CPU tensors at their size (:func:`pin_tensors`) so each load is a direct host-to-device copy
    (7 -> 52 GiB/s on B300).

    Tensors that share an object stay shared; already pinned ones are kept as is; a failed pin keeps the pageable
    tensors.
    """
    tensors = [v for d in backup for v in d.values() if isinstance(v, torch.Tensor)]
    try:
        pinned = dict(zip(map(id, tensors), pin_tensors(tensors)))
    except RuntimeError as e:
        logger.warning(f"[offload] keeping the roundtrip backup pageable, pinning it failed: {e}")
        return backup
    return tuple({k: pinned.get(id(v), v) for k, v in d.items()} for d in backup)


_HOST_COPIES_ATTR = "_roundtrip_host_copies"
_INPLACE_OFFLOAD_ENTRIES_ATTR = "_sfsdp_offload_entries"
# Arbitrary per-rank copy budget; an individual tensor can exceed it.
_PIN_BATCH_BYTES = 1 << 30


def _uses_inplace_offload(model: Any) -> bool:
    """Return whether ``model.to`` owns a persistent in-place offload state."""
    return hasattr(model, _INPLACE_OFFLOAD_ENTRIES_ATTR)


def _pageable_batches(host_copies: WeakIdKeyDictionary) -> Generator[list[torch.Tensor], None, None]:
    keys = [key for key, host in host_copies.items() if host.numel() and not host.is_pinned()]
    batch, nbytes = [], 0
    for key in keys:
        size = host_copies[key].numel() * host_copies[key].element_size()
        if batch and nbytes + size > _PIN_BATCH_BYTES:
            yield batch
            batch, nbytes = [], 0
        batch.append(key)
        nbytes += size
    if batch:
        yield batch


@torch.inference_mode(False)
def _pin_recorded(host_copies: WeakIdKeyDictionary) -> None:
    """Release each pageable batch before allocating the next pinned copy."""
    pinned_any = False
    for keys in _pageable_batches(host_copies):
        try:
            pinned = pin_tensors([host_copies[key] for key in keys])
        except RuntimeError as e:
            logger.warning(f"[offload] keeping the roundtrip host copies pageable, pinning them failed: {e}")
            return
        for key, host in zip(keys, pinned, strict=True):
            host_copies[key] = host
        pinned_any = True
    if pinned_any:
        release_host_caches()


def _move_to_device(model: torch.nn.Module, device: str | torch.device) -> None:
    """``model.to(device)`` that remembers each moved tensor's host original."""
    host_copies: WeakIdKeyDictionary = getattr(model, _HOST_COPIES_ATTR)

    def to_device(t: torch.Tensor) -> torch.Tensor:
        out = t.to(device, non_blocking=True)
        if out is not t and t.device.type == "cpu":
            # A Parameter keeps its identity and takes ``out``'s data; a buffer is replaced by ``out``.
            host_copies[t if isinstance(t, torch.nn.Parameter) else out] = t.detach()
        return out

    model._apply(to_device)
    # Only once _apply is done: graph weight offload takes a host-built weight into its own
    # pinned pool on the first move, and a weight it took is never recorded here.
    _pin_recorded(host_copies)


def _move_to_host(model: torch.nn.Module) -> None:
    """``model.to("cpu")`` that hands back the host originals instead of copying."""
    host_copies: WeakIdKeyDictionary = getattr(model, _HOST_COPIES_ATTR)

    def to_host(t: torch.Tensor) -> torch.Tensor:
        host = host_copies.pop(t, None)
        return host if host is not None else t.to("cpu")

    model._apply(to_host)


class OffloadUtils:
    """Stateless utilities for CPU<->GPU roundtrip offload with persistent CPU backup."""

    @staticmethod
    def setup(model: Any, mode: OffloadMode, device: str | torch.device) -> None:
        """Place model on the correct device, create CPU backup, and offload.

        After this call the model is in its "idle" state: on GPU for GPU mode,
        on CPU for ROUNDTRIP mode, untouched for NONE mode.  Callers no longer
        need a separate ``maybe_offload`` after ``setup``.
        """
        if mode == OffloadMode.NONE:
            return
        model.to(mode.resolve_device(device))
        if mode == OffloadMode.ROUNDTRIP:
            if _uses_inplace_offload(model):
                # The initial .to("cpu") above captured the fully loaded and
                # post-processed SimpleFSDP shards. Roundtrip inference treats
                # weights as immutable, so later offloads can directly release
                # CUDA storage instead of copying the same shards back to CPU.
                from lightx2v.models.networks.magi2_s5000.distributed.simple_fsdp.offload import enable_reusable_host_snapshot

                enable_reusable_host_snapshot(model)
            elif isinstance(model, torch.nn.Module):
                setattr(model, _HOST_COPIES_ATTR, WeakIdKeyDictionary())
            else:
                backup = ModuleStateUtils.backup(model)
                if PLATFORM.is_available():
                    backup = _pin_backup(backup)
                    ModuleStateUtils.restore(model, backup)
                    release_host_caches()
                setattr(model, _BACKUP_ATTR, backup)

    @staticmethod
    def maybe_load(model: Any, mode: OffloadMode, device: str | torch.device) -> None:
        """Load model only when configured for roundtrip offload."""
        if mode == OffloadMode.ROUNDTRIP:
            OffloadUtils.load(model, device)

    @staticmethod
    def maybe_offload(model: Any, mode: OffloadMode) -> None:
        """Offload model only when configured for roundtrip offload."""
        if mode == OffloadMode.ROUNDTRIP:
            OffloadUtils.offload(model)

    @staticmethod
    @contextlib.contextmanager
    def on_device(model: Any, mode: OffloadMode, device: str | torch.device) -> Generator[None, None, None]:
        """``model``'s weights on ``device`` for the block when it round-trips, and back on the host after it, after a
        failed load or block too, so a caller that survives the failure gets the GPU back. An offload after a load that failed partway hands back what it moved. A ``None`` model, one this
        rank does not hold, moves nothing."""
        if model is None:
            yield
            return
        try:
            OffloadUtils.maybe_load(model, mode, device)
            yield
        finally:
            OffloadUtils.maybe_offload(model, mode)

    @staticmethod
    def load(model: Any, device: str | torch.device) -> None:
        """Load a model configured for roundtrip offload to GPU."""
        if hasattr(model, _HOST_COPIES_ATTR):
            _move_to_device(model, device)
            return
        if not hasattr(model, _BACKUP_ATTR) and not _uses_inplace_offload(model):
            raise RuntimeError("OffloadUtils.setup() must be called with roundtrip mode before load()")
        model.to(device)

    @staticmethod
    def offload(model: Any) -> None:
        """Restore CPU tensor pointers so GPU weights become unreferenced and GC-able."""
        # SimpleFSDP keeps DTensor identities stable and implements model.to("cpu")
        # by freeing each local shard's CUDA storage in place.  The generic
        # param.data backup path cannot offload those shards and silently leaves
        # the full model resident on GPU.
        if _uses_inplace_offload(model):
            model.to("cpu")
            return

        backup: ModuleStateBackup | None = getattr(model, _BACKUP_ATTR, None)
        if hasattr(model, _HOST_COPIES_ATTR):
            _move_to_host(model)
        elif backup is not None:
            ModuleStateUtils.restore(model, backup)
        else:
            model.to("cpu")
            return
        if PLATFORM.is_available():
            PLATFORM.synchronize()
            PLATFORM.empty_cache()
