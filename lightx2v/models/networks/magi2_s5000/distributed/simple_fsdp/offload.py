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

"""In-place CPU offload for SimpleFSDP-sharded models (model-agnostic).

``nn.Module._apply`` cannot move DTensors after compilation (``swap_tensors``
refuses dynamo weakrefs). ``.to("cpu")`` instead offloads each local shard's
CUDA storage in place; ``.to(cuda)`` / ``.cuda()`` restores; other ``.to()``
calls are no-ops, except cross-device moves which raise. Restores always target
the device used when sharding. Parameter / DTensor objects stay put, so the compiled graph
and its guards remain valid.

Offloaded params still report ``device.type == "cuda"`` (DTensor spec unchanged);
the builder's forward wrapper auto-restores as a safety net.

By default every offload refreshes the host copy, preserving normal ``.cpu()``
semantics for mutable weights. Immutable inference models may explicitly reuse
the first host snapshot so later offloads only release CUDA storage.

Each move still runs torch's ``_apply`` recursion over the model, with every
sharded module's own ``_apply`` a pass-through, so a submodule that overrides it
(e.g. one compiled with graph weight offload) places its own tensors. Any other
``_apply`` (dtype casts, ``to_empty``, a submodule's own ``.to()``) raises.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from contextvars import ContextVar

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.common import print_rank_0

_HOST_SNAPSHOT_VALID_ATTR = "_sfsdp_host_snapshot_valid"
_REUSE_HOST_SNAPSHOT_ATTR = "_sfsdp_reuse_host_snapshot"


def enable_reusable_host_snapshot(model: nn.Module) -> None:
    """Reuse the current host snapshot when subsequently offloading *model*.

    This is only valid for immutable inference weights. The model must already
    have been offloaded once, ensuring that the snapshot includes all checkpoint
    loading and post-load weight transformations.
    """
    if not getattr(model, "_sfsdp_offloaded", False) or not getattr(model, _HOST_SNAPSHOT_VALID_ATTR, False):
        raise RuntimeError("SimpleFSDP model must be offloaded once before reusing its host snapshot")
    setattr(model, _REUSE_HOST_SNAPSHOT_ATTR, True)


def disable_device_movement(model: nn.Module) -> None:
    """Reroute ``model.to(...)`` / ``.cuda()`` / ``.cpu()`` around ``nn.Module._apply``."""
    model._sfsdp_restore_device = PLATFORM.device()

    def _to(self, *args, **kwargs):
        device, dtype, _non_blocking, _memory_format = torch._C._nn._parse_to(*args, **kwargs)
        if dtype is not None:
            print_rank_0(f"SimpleFSDP: ignoring model.to(dtype={dtype}) on the sharded model")
        if device is not None:
            if device.type == "cpu":
                _offload(self)
            else:
                _validate_restore_device(self, device)
                _restore(self)
        return self

    def _cuda(self, device=None):
        if device is not None:
            target = PLATFORM.device(device) if isinstance(device, int) else torch.device(device)
            _validate_restore_device(self, target)
        _restore(self)
        return self

    def _cpu(self):
        _offload(self)
        return self

    model.to = _to.__get__(model, type(model))
    model.cuda = _cuda.__get__(model, type(model))
    model.cpu = _cpu.__get__(model, type(model))
    for module in model.modules():
        module.__class__ = _with_pass_through_apply(type(module))


_PASS_THROUGH_CLASSES: dict[type, type] = {}

_DEVICE_MOVE_MODULES: ContextVar[frozenset[nn.Module]] = ContextVar("simple_fsdp_device_move_modules", default=frozenset())


@contextlib.contextmanager
def _device_move(model: nn.Module) -> Iterator[None]:
    token = _DEVICE_MOVE_MODULES.set(frozenset(model.modules()))
    try:
        yield
    finally:
        _DEVICE_MOVE_MODULES.reset(token)


def _with_pass_through_apply(cls: type) -> type:
    """``cls`` with an ``_apply`` that only recurses: torch's would swap the traced DTensors.
    The same per-instance class swap SimpleFSDP's parametrization already does.
    Outside a root-model device move it raises instead of silently skipping the tensors."""
    if getattr(cls, "_sfsdp_pass_through_apply", False):
        return cls
    sub = _PASS_THROUGH_CLASSES.get(cls)
    if sub is None:

        def _apply(self, fn, recurse=True):
            if self not in _DEVICE_MOVE_MODULES.get():
                raise RuntimeError(
                    f"SimpleFSDP: {type(self).__qualname__}._apply is unsupported on a sharded model; "
                    "only root-model device moves are supported "
                    "(dtype casts, to_empty and submodule-level moves would swap the traced DTensors)"
                )
            if recurse:
                for child in self.children():
                    child._apply(fn)
            return self

        sub = type(cls.__name__, (cls,), {"_apply": _apply, "_sfsdp_pass_through_apply": True})
        sub.__qualname__ = cls.__qualname__
        sub.__module__ = cls.__module__
        _PASS_THROUGH_CLASSES[cls] = sub
    return sub


def _offload(model: nn.Module) -> None:
    # The recursion first, so a submodule releasing its own shards leaves them storage-free here.
    with _device_move(model):
        nn.Module.to(model, torch.device("cpu"))
    offload_local_shards(model)


def _validate_restore_device(model: nn.Module, device: torch.device) -> None:
    if device.index is None and device.type == PLATFORM.device_type:
        device = PLATFORM.device()
    if device != model._sfsdp_restore_device:
        raise ValueError(f"SimpleFSDP cannot move shards from {model._sfsdp_restore_device} to {device}")


def _restore(model: nn.Module) -> None:
    restore_local_shards(model)
    with _device_move(model):
        nn.Module.to(model, model._sfsdp_restore_device)


@torch.no_grad()
def offload_local_shards(model: nn.Module) -> None:
    """Free each param's CUDA storage in place, keeping a pinned-host copy.

    Uses ``DTensor._local_tensor`` (not ``to_local()``, whose autograd view
    forbids in-place ``copy_`` on restore) and ``untyped_storage().resize_(0)``.
    No tensor object is replaced, so this is compile-safe. Buffers stay on CUDA.
    Idempotent; host buffers are allocated once. Their contents are refreshed
    unless :func:`enable_reusable_host_snapshot` has opted an immutable model
    into direct CUDA-storage release.

    Shards without CUDA storage get no entry: whoever freed them, e.g. the
    compiler's graph weight offload, owns their only copy.
    """
    if getattr(model, "_sfsdp_offloaded", False):
        return
    import time

    t0 = time.perf_counter()
    entries = getattr(model, "_sfsdp_offload_entries", None)
    if entries is None:
        entries = []
        seen_storages: set[int] = set()
        for name, p in model.named_parameters():
            local = p._local_tensor if isinstance(p, DTensor) else p.data
            if local.untyped_storage().nbytes() == 0:
                continue
            storage_key = id(local.untyped_storage())
            if storage_key in seen_storages:
                print_rank_0(f"SimpleFSDP offload: {name} shares storage with an earlier param; skipping")
                continue
            seen_storages.add(storage_key)
            try:
                host = torch.empty_like(local, device="cpu", pin_memory=local.device.type == PLATFORM.device_type)
            except RuntimeError:  # pin_memory failed -> pageable fallback
                host = torch.empty_like(local, device="cpu")
            entries.append((local, host, local.untyped_storage().nbytes()))
        model._sfsdp_offload_entries = entries

    reuse_snapshot = getattr(model, _REUSE_HOST_SNAPSHOT_ATTR, False)
    snapshot_valid = getattr(model, _HOST_SNAPSHOT_VALID_ATTR, False)
    refresh_snapshot = not (reuse_snapshot and snapshot_valid)
    if refresh_snapshot:
        for local, host, _nbytes in entries:
            host.copy_(local, non_blocking=True)
    PLATFORM.synchronize()
    if refresh_snapshot:
        setattr(model, _HOST_SNAPSHOT_VALID_ATTR, True)

    total = 0
    for local, _host, nbytes in entries:
        local.untyped_storage().resize_(0)
        total += nbytes
    PLATFORM.empty_cache()
    model._sfsdp_offloaded = True
    elapsed = time.perf_counter() - t0
    if refresh_snapshot:
        print_rank_0(f"SimpleFSDP: offloaded {total / 2**30:.1f} GiB of local shards to CPU in {elapsed:.2f}s")
    else:
        print_rank_0(
            f"SimpleFSDP: released {total / 2**30:.1f} GiB of local shard CUDA storage "
            f"using the existing CPU snapshot in {elapsed:.2f}s"
        )


@torch.no_grad()
def restore_local_shards(model: nn.Module) -> None:
    """Undo :func:`offload_local_shards`. Idempotent (no-op if not offloaded)."""
    if not getattr(model, "_sfsdp_offloaded", False):
        return
    import time

    t0 = time.perf_counter()
    total = 0
    for local, host, nbytes in model._sfsdp_offload_entries:
        local.untyped_storage().resize_(nbytes)
        local.copy_(host, non_blocking=True)
        total += nbytes
    PLATFORM.synchronize()
    model._sfsdp_offloaded = False
    print_rank_0(f"SimpleFSDP: restored {total / 2**30:.1f} GiB of local shards to CUDA in {time.perf_counter() - t0:.2f}s")
