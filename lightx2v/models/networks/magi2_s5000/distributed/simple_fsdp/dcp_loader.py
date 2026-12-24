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

"""SimpleFSDP checkpoint loading via DCP.

``dcp.load`` fills each rank's local shards from a safetensors dir; DCP handles hybrid meshes, partial reads and
resharding, and the reads themselves go through :mod:`inference.model.magi2.checkpointing.fast_safetensors`.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import replace
from functools import partial
from typing import Optional

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.checkpoint._hf_utils import CUSTOM_METADATA_KEY, SAVED_OFFSETS_KEY, SUFFIX, _HFStorageInfo
from torch.distributed.checkpoint.hf_storage import HuggingFaceStorageReader
from torch.distributed.checkpoint.metadata import (
    ChunkStorageMetadata,
    Metadata,
    MetadataIndex,
    StorageMeta,
    TensorProperties,
    TensorStorageMetadata,
)
from torch.distributed.checkpoint.planner import LoadPlan, LoadPlanner
from torch.futures import Future

from lightx2v.models.networks.magi2_s5000.model.magi2 import fast_safetensors
from lightx2v.models.networks.magi2_s5000.common import print_rank_0

_PLANNING_GROUP: dist.ProcessGroup | None = None


def _planning_group() -> dist.ProcessGroup | None:
    """Host-side group for ``dcp.load``'s plan gathering.

    DCP collects every rank's load plan on the coordinator. Over NCCL that
    lands on the GPU, and for a 400B checkpoint it leaves rank 0 holding
    ~1.9 GiB that torch never sees and never gets back. Plans are metadata,
    so keep them on the host; the reads themselves are local and use no
    collectives.
    """
    global _PLANNING_GROUP
    if not dist.is_initialized():
        return None
    if _PLANNING_GROUP is None:
        # Collective: every rank reaches this via load_sharded_state_dict_dcp.
        _PLANNING_GROUP = dist.new_group(backend="gloo")
    return _PLANNING_GROUP


# Parallel shard reads; matches torchtitan's quantized reader.
READ_THREADS = 4


def _read_safetensors_metadata(*, paths: list[str], load_id: str) -> Metadata:
    tensors, storage = {}, {}
    for path in paths:
        entries, extra = fast_safetensors.read_header_with_metadata(path)
        shard_offsets = json.loads(extra[CUSTOM_METADATA_KEY]) if extra.get(CUSTOM_METADATA_KEY) else None
        for key, entry in entries.items():
            offsets = shard_offsets[key][SAVED_OFFSETS_KEY] if shard_offsets is not None else [0] * len(entry.shape)
            size = torch.Size(first + count for first, count in zip(offsets, entry.shape, strict=True))
            chunk = ChunkStorageMetadata(offsets=torch.Size(offsets), sizes=torch.Size(entry.shape))
            if key in tensors:
                tensors[key].chunks.append(chunk)
                tensors[key].size = torch.Size(max(old, new) for old, new in zip(tensors[key].size, size, strict=True))
            else:
                tensors[key] = TensorStorageMetadata(properties=TensorProperties(dtype=entry.dtype), size=size, chunks=[chunk])
            storage[MetadataIndex(fqn=key, offset=offsets)] = _HFStorageInfo(
                relative_path=path, shape=torch.Size(entry.shape), dtype=entry.dtype
            )
    return Metadata(state_dict_metadata=tensors, storage_data=storage, storage_meta=StorageMeta(load_id=load_id))


class SafetensorsDirReader(HuggingFaceStorageReader):
    """Caches ``read_metadata`` so the shard scan (key resolve + ``dcp.load``) runs once.

    ``read_data`` reads every request that is one contiguous byte run with
    :mod:`inference.model.magi2.checkpointing.fast_safetensors`; the rest go through the stock reader.
    """

    def __init__(self, path: str, thread_count: int = READ_THREADS) -> None:
        super().__init__(path=path, thread_count=thread_count)
        self._cached_metadata: Optional[Metadata] = None

    def read_metadata(self) -> Metadata:
        if self._cached_metadata is None:
            self._cached_metadata = _read_safetensors_metadata(
                paths=[path for path in self.fs.ls(self.path) if path.endswith(SUFFIX)], load_id=self.load_id
            )
        return self._cached_metadata

    def read_data(self, plan: LoadPlan, planner: LoadPlanner) -> Future[None]:
        # Despite its name, HuggingFaceStorageReader stores the shard path joined with the checkpoint root,
        # and its own read_data opens it as is.
        paths = {self.storage_data[item.storage_index].relative_path for item in plan.items}
        headers = {path: fast_safetensors.read_header(path) for path in paths}
        reads, rest = [], []
        for item in plan.items:
            path = self.storage_data[item.storage_index].relative_path
            entry = headers[path][item.storage_index.fqn]
            span = fast_safetensors.slice_range(entry, item.storage_offsets, item.lengths)
            if span is None:
                rest.append(item)
                continue
            target = planner.resolve_tensor(item).detach()
            commit = partial(planner.commit_tensor, item)
            reads.append(fast_safetensors.Read(path, *span, entry.dtype, target, commit))
        start = time.perf_counter()
        nbytes = fast_safetensors.read_all(reads)
        elapsed = time.perf_counter() - start
        print_rank_0(
            f"SimpleFSDP load: fast read {nbytes / 2**30:.1f} GiB on rank 0 in {elapsed:.1f}s "
            f"({nbytes / 2**30 / max(elapsed, 1e-9):.2f} GiB/s); {len(rest)} request(s) via the stock reader"
        )
        if rest:
            return super().read_data(replace(plan, items=rest), planner)
        fut: Future[None] = Future()
        fut.set_result(None)
        return fut


@torch.no_grad()
def load_sharded_state_dict_dcp(
    model: nn.Module,
    reader: SafetensorsDirReader,
    *,
    rebuildable_keys: frozenset[str] = frozenset(),
    log_prefix: str = "SimpleFSDP load",
) -> None:
    """Fill every local shard of the already sharded ``model`` (``dcp.load`` writes the DTensors in place).
    ``rebuildable_keys`` (e.g. rope tables) are skipped; any other missing key raises."""
    checkpoint_dir = str(reader.path)
    if not os.path.isdir(checkpoint_dir):
        raise FileNotFoundError(f"{log_prefix}: checkpoint dir {checkpoint_dir!r} does not exist")
    on_disk = reader.read_metadata().state_dict_metadata

    target = model.state_dict()
    skipped = sorted(key for key in target if key in rebuildable_keys)
    state_dict = {key: value for key, value in target.items() if key not in rebuildable_keys}
    missing = [key for key in state_dict if key not in on_disk]
    if missing:
        raise RuntimeError(
            f"{log_prefix}: {checkpoint_dir} is missing {len(missing)} required tensor(s); examples={missing[:8]}. "
            "Refusing to continue because model.to_empty() leaves missing shards uninitialized."
        )
    if skipped:
        print_rank_0(f"{log_prefix}: skipping {len(skipped)} rebuildable computed tensor(s) absent from checkpoint ({skipped[:8]})")
    print_rank_0(
        f"{log_prefix}: dcp.load of {len(state_dict)} tensor(s) from {checkpoint_dir} "
        f"({fast_safetensors.threads()} read threads)"
    )
    # Load plan comes from local DTensor shards; reader does partial reads.
    dcp.load(state_dict, storage_reader=reader, process_group=_planning_group())
    print_rank_0(f"{log_prefix}: all {len(state_dict)} tensors loaded")
