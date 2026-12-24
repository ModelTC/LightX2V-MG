# Copyright (c) 2025 SandAI. All Rights Reserved.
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

import logging
import os
import traceback
from typing import Callable

import torch
import torch.distributed as dist
from lightx2v.models.networks.magi2_s5000.common import envs


def _current_rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return envs.RANK


_previous_record_factory = logging.getLogRecordFactory()


def _rank_record_factory(*args, **kwargs):
    record = _previous_record_factory(*args, **kwargs)
    record.rank = _current_rank()
    if record.exc_info and record.exc_info[0] is not None:
        # The pod log collector keeps only ``message``; a separate exception field never reaches CMS.
        try:
            message = record.getMessage()
        except Exception:
            return record
        record.msg = f"{message}\n{''.join(traceback.format_exception(*record.exc_info)).rstrip()}"
        record.args = None
        record.exc_info = None
    return record


class GlobalLogger:
    _logger = None

    @classmethod
    def get_logger(cls, name=__name__, level=logging.INFO):
        if cls._logger is None:
            cls._logger = logging.getLogger("magi2")
            cls._logger.setLevel(level)
            logging.setLogRecordFactory(_rank_record_factory)
            if not logging.getLogger().handlers:
                handler = logging.StreamHandler()
                handler.setFormatter(logging.Formatter("%(asctime)s [rank %(rank)s] %(levelname)s %(name)s: %(message)s"))
                logging.basicConfig(level=level, handlers=[handler])
        return cls._logger


logger = GlobalLogger.get_logger()


def print_per_rank(message, *args, **kwargs):
    logger.info(message, *args, **kwargs)


def print_rank_0(message, *args, **kwargs):
    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() == 0:
            logger.info(message, *args, **kwargs)
        return

    if envs.RANK == 0:
        logger.info(message, *args, **kwargs)


def _read_proc_kib(path: str) -> dict[str, int]:
    """The ``kB`` fields of a ``/proc`` status-style file, in bytes."""
    sizes = {}
    with open(path) as f:
        for line in f:
            key, value = line.split(":", 1)
            if value.endswith("kB\n"):
                sizes[key] = int(value.split()[0]) * 1024
    return sizes


def _host_mem_info(gib: int) -> str:
    """This process's resident host memory now and at its peak (pinned offload buffers included), and what the
    whole node still has available; empty where ``/proc`` is missing."""
    try:
        status = _read_proc_kib("/proc/self/status")
        meminfo = _read_proc_kib("/proc/meminfo")
    except OSError:
        return ""
    return (
        f", cpu rss: {round(status['VmRSS'] / gib, 2)} GiB,"
        f" cpu max_rss: {round(status['VmHWM'] / gib, 2)} GiB,"
        f" node available: {round(meminfo['MemAvailable'] / gib, 2)} GiB"
    )


_CGROUP_ROOT = "/sys/fs/cgroup"


def _read_cgroup(name: str) -> str | None:
    try:
        with open(os.path.join(_CGROUP_ROOT, name)) as f:
            return f.read()
    except OSError:
        return None


def _pod_mem_info(gib: int) -> str:
    """The pod's memory as its cgroup (v2) counts it, all processes together, which is what a pod memory limit is
    enforced on. Anon + shmem (pinned and shared offload weights included) has to fit under the limit; the page cache
    that ``current`` and ``peak`` also count is reclaimed first. ``peak`` covers the pod's whole life. Empty without
    cgroup v2."""
    stat = _read_cgroup("memory.stat")
    if stat is None:
        return ""
    sizes = dict(line.split() for line in stat.splitlines())
    message = f", pod anon+shmem: {round((int(sizes['anon']) + int(sizes['shmem'])) / gib, 2)} GiB"
    for name in ("current", "peak"):
        value = _read_cgroup(f"memory.{name}")
        if value is not None:
            message += f", pod {name}: {round(int(value) / gib, 2)} GiB"
    limit = _read_cgroup("memory.max")
    if limit is not None and limit.strip() != "max":
        message += f", pod limit: {round(int(limit) / gib, 2)} GiB"
    return message


def print_mem_info_rank_0(prefix: str = "", all_ranks: bool = False):
    """Print the allocated and reserved GPU memory of this rank's device, this process's host memory and the pod's,
    from rank 0 or with ``all_ranks`` from every rank."""
    from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM

    gib = 1024 * 1024 * 1024
    allocated = PLATFORM.memory_allocated() / gib
    max_allocated = PLATFORM.max_memory_allocated() / gib
    reserved = PLATFORM.memory_reserved() / gib
    max_reserved = PLATFORM.max_memory_reserved() / gib

    message = (
        prefix + f" rank {torch.distributed.get_rank() if torch.distributed.is_initialized() else 0}"
        f" memory allocated: {round(allocated, 2)} GiB,"
        f" max_allocated: {round(max_allocated, 2)} GiB,"
        f" reserved: {round(reserved, 2)} GiB,"
        f" max_reserved: {round(max_reserved, 2)} GiB"
    )

    # What the card holds beyond the allocator: the CUDA context, NCCL buffers, library
    # workspaces. Read here so it shares an instant with the figures above, because
    # differencing a reserved figure against an nvidia-smi sample taken seconds later is
    # what once made a 1.4 GiB overhead look like 13 GiB. Only when a context already
    # exists: mem_get_info would create one, and the text encoder runs CPU-only to avoid
    # exactly that.
    if PLATFORM.is_initialized():
        free, total = PLATFORM.mem_get_info()
        on_card = (total - free) / gib
        message += f", on card: {round(on_card, 2)} GiB, outside torch: {round(on_card - reserved, 2)} GiB"
    message += _host_mem_info(gib) + _pod_mem_info(gib)

    (print_per_rank if all_ranks else print_rank_0)(message)


def print_model_size(model: torch.nn.Module, prefix: str = "", print_func: Callable[[str], None] = print):
    model_size_gb = sum([p.nelement() * p.element_size() for p in model.parameters()]) / (1024**3)
    parameter_count = sum([p.nelement() for p in model.parameters()])
    print_func(f"{prefix} Model size: {model_size_gb:.2f} GB, parameter count: {parameter_count}")


_PRINT_ONCE_KEYS = set()


def print_once(msg: str, *args, **kwargs):
    if msg not in _PRINT_ONCE_KEYS:
        _PRINT_ONCE_KEYS.add(msg)
        print_rank_0(msg, *args, **kwargs)
