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

"""Parallel chunked ``pread`` of safetensors byte ranges.

safetensors maps files and faults pages in on first touch. On the shared FUSE
filesystem one stream is latency-bound (~0.3 GiB/s), faults from several threads
of one process do not scale, and nothing stays in the page cache, so a prefetch
pass does not help either. Throughput only comes from many concurrent large
reads straight into the destination memory, which is what this module does: it
splits every requested range into ``MAGI2_LOAD_CHUNK_MB`` chunks and lets
``MAGI2_LOAD_THREADS`` threads pull them from one queue (so a slow file cannot
stall the tail). CUDA destinations go through a per-thread
pinned bounce buffer. Chunks
land in the destination as they are read.

``MAGI2_FAST_SAFETENSORS=0`` restores the stock safetensors readers.
"""

from __future__ import annotations

import contextlib
import json
import mmap
import os
import queue
import socket
import struct
import threading
import zlib
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from typing import Callable, Optional

import torch
import torch.distributed as dist
from safetensors.torch import _getdtype

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.common import envs


def enabled() -> bool:
    return envs.MAGI2_FAST_SAFETENSORS


def threads() -> int:
    return envs.MAGI2_LOAD_THREADS


def _chunk_bytes() -> int:
    return envs.MAGI2_LOAD_CHUNK_MB << 20


@dataclass(frozen=True)
class TensorEntry:
    dtype: torch.dtype
    shape: tuple[int, ...]
    offset: int  # absolute file offset of the first byte
    nbytes: int


def read_header(path: str) -> dict[str, TensorEntry]:
    """Tensor entries of ``path``."""
    return read_header_with_metadata(path)[0]


@lru_cache(maxsize=None)
def read_header_with_metadata(path: str) -> tuple[dict[str, TensorEntry], dict[str, str]]:
    """Read tensor entries and file metadata without mapping the payload."""
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    base = 8 + n
    metadata = header.get("__metadata__") or {}
    entries = {
        key: TensorEntry(
            _getdtype(v["dtype"]),
            tuple(v["shape"]),
            base + v["data_offsets"][0],
            v["data_offsets"][1] - v["data_offsets"][0],
        )
        for key, v in header.items()
        if key != "__metadata__"
    }
    return entries, metadata


def slice_range(entry: TensorEntry, offsets, lengths) -> Optional[tuple[int, int]]:
    """``(file_offset, nbytes)`` of ``entry[offsets : offsets + lengths]`` if it is one contiguous run, else None.

    Contiguous means: leading dims of length 1, one partial dim, trailing dims full.
    """
    shape = entry.shape
    if len(offsets) != len(shape) or len(lengths) != len(shape):
        return None
    k = next((d for d in range(len(shape)) if lengths[d] != 1), len(shape))
    if any(offsets[d] != 0 or lengths[d] != shape[d] for d in range(k + 1, len(shape))):
        return None
    item = entry.dtype.itemsize
    stride, elem = 1, 0
    for d in range(len(shape) - 1, -1, -1):
        elem += offsets[d] * stride
        stride *= shape[d]
    numel = 1
    for n in lengths:
        numel *= n
    return entry.offset + elem * item, numel * item


def _rows(entry: TensorEntry, start: int, count: int) -> TensorEntry:
    """``entry[start : start + count]`` along dim 0."""
    if not 0 <= start < start + count <= entry.shape[0]:
        raise ValueError(f"rows [{start}, {start + count}) out of dim 0 of {entry.shape}")
    rest = entry.shape[1:]
    offset, nbytes = slice_range(entry, (start, *(0,) * len(rest)), (count, *rest))
    return replace(entry, shape=(count, *rest), offset=offset, nbytes=nbytes)


@dataclass
class Read:
    """Fill ``dest`` (any device, layout, or dtype) from the ``nbytes`` of ``dtype`` data at ``offset`` in ``path``.

    ``done(dest)`` runs once all bytes have landed (and, for CUDA, been synchronized).
    """

    path: str
    offset: int
    nbytes: int
    dtype: torch.dtype
    dest: torch.Tensor
    done: Optional[Callable[[torch.Tensor], None]] = None


class _Job:
    def __init__(self, read: Read) -> None:
        self.read = read
        dest = read.dest
        if dest.numel() * read.dtype.itemsize != read.nbytes:
            raise ValueError(
                f"{read.path}: {read.nbytes} bytes do not fill a {read.dtype} tensor of shape {tuple(dest.shape)}"
            )
        # Bytes land in ``buf``; a non-contiguous or differently typed dest gets a staging copy at the end.
        self.direct = dest.is_contiguous() and dest.dtype == read.dtype
        self.buf: Optional[torch.Tensor] = dest if self.direct else None
        self.pending = 0
        self.lock = threading.Lock()

    def bytes(self) -> torch.Tensor:
        """``buf`` as bytes. Staging is allocated by the first chunk and freed by ``finish``, so only the jobs being
        read hold one."""
        with self.lock:
            if self.buf is None:
                self.buf = torch.empty(self.read.dest.shape, dtype=self.read.dtype, device=self.read.dest.device)
            return self.buf.view(-1).view(torch.uint8)

    def finish(self) -> None:
        if not self.direct and self.buf is not None:
            self.read.dest.copy_(self.buf)
            if self.buf.device.type == PLATFORM.device_type:
                PLATFORM.current_stream().synchronize()
            self.buf = None
        if self.read.done is not None:
            self.read.done(self.read.dest)


def read_all(reads: list[Read], num_threads: Optional[int] = None) -> int:
    """Run every read with a shared pool of threads and return the bytes read; raises the first error."""
    if not reads:
        return 0
    chunk = _chunk_bytes()
    jobs = [_Job(r) for r in reads]
    work: queue.SimpleQueue = queue.SimpleQueue()
    for job in jobs:
        n = job.read.nbytes
        if n == 0:
            job.finish()
            continue
        for start in range(0, n, chunk):
            work.put((job, start, min(chunk, n - start)))
            job.pending += 1

    fds = {path: os.open(path, os.O_RDONLY) for path in {r.path for r in reads}}
    errors: list[BaseException] = []
    device = PLATFORM.current_device() if PLATFORM.is_available() else None
    num_threads = num_threads or threads()

    def worker(index: int) -> None:
        bounce: Optional[torch.Tensor] = None
        stream: Optional[PLATFORM.Stream] = None
        if device is not None:
            PLATFORM.set_device(device)
        while not errors:
            try:
                job, start, n = work.get_nowait()
            except queue.Empty:
                return
            try:
                fd, at = fds[job.read.path], job.read.offset + start
                dst = job.bytes()[start : start + n]
                on_device = dst.device.type == PLATFORM.device_type
                if on_device and bounce is None:
                    bounce = torch.empty(chunk, dtype=torch.uint8, pin_memory=True)
                    stream = PLATFORM.Stream()
                landed = bounce[:n] if on_device else dst
                _pread_into(fd, landed, at)
                if on_device:
                    with PLATFORM.stream(stream):
                        dst.copy_(landed, non_blocking=True)
                    stream.synchronize()
                with job.lock:
                    job.pending -= 1
                    last = job.pending == 0
                if last:
                    if stream is not None:
                        with PLATFORM.stream(stream):
                            job.finish()
                    else:
                        job.finish()
            except BaseException as e:  # noqa: BLE001 - re-raised by the caller thread
                errors.append(e)
                return

    pool = [threading.Thread(target=worker, args=(i,), name=f"st-read-{i}", daemon=True) for i in range(num_threads)]
    try:
        for t in pool:
            t.start()
        for t in pool:
            t.join()
    finally:
        for fd in fds.values():
            os.close(fd)
    if errors:
        raise errors[0]
    return sum(r.nbytes for r in reads)


def _pread_into(fd: int, dst: torch.Tensor, offset: int) -> None:
    view = memoryview(dst.numpy())
    done = 0
    while done < len(view):
        n = os.preadv(fd, [view[done:]], offset + done)
        if n <= 0:
            raise OSError(f"short read at offset {offset + done}")
        done += n


def _pwrite_at(fd: int, offset: int, src: torch.Tensor) -> None:
    view = memoryview(src.reshape(-1).view(torch.uint8).numpy())
    done = 0
    while done < len(view):
        done += os.pwrite(fd, view[done:], offset + done)


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _shared_layout(out: dict[str, torch.Tensor], shared: Callable[[str], bool]):
    """Stable fingerprint of every key that will sit in the shm file, as it is returned (after ``cast``)."""
    return tuple((k, str(out[k].dtype), tuple(out[k].shape), _nbytes(out[k])) for k in sorted(k for k in out if shared(k)))


def _same_host_peers(group: Optional[dist.ProcessGroup], layout) -> Optional[tuple[int, int, int]]:
    """``(rank, size, pid of rank 0)`` if every rank of ``group`` runs on this host, else None.

    Every rank of ``group`` must call this together. ``layout`` is gathered with the host/pid
    so a mismatched shared-key set cannot open a different shm file and read zeros.
    """
    if group is None or not dist.is_initialized() or dist.get_world_size(group) == 1:
        return None
    size = dist.get_world_size(group)
    peers: list = [None] * size
    dist.all_gather_object(peers, (socket.gethostname(), os.getpid(), layout), group=group)
    for i, peer in enumerate(peers):
        if peer[2] != layout:
            raise RuntimeError(
                f"shared safetensors layout differs: rank {dist.get_rank(group)} has {layout}, rank {i} has {peer[2]}"
            )
    if len({host for host, _, _ in peers}) != 1:
        return None
    return dist.get_rank(group), size, peers[0][1]


def _join_or_raise(exc: BaseException | None, group: dist.ProcessGroup) -> None:
    """If any rank failed, every rank raises (the local exception, or a summary of the peers)."""
    reports = [None] * dist.get_world_size(group)
    dist.all_gather_object(reports, None if exc is None else f"{type(exc).__name__}: {exc}", group=group)
    if all(r is None for r in reports):
        return
    if exc is not None:
        raise exc
    failed = [f"rank {i}: {r}" for i, r in enumerate(reports) if r]
    raise RuntimeError("peer failed during shared safetensors load: " + "; ".join(failed))


def load_tensors(
    keys_by_file: dict[str, list[str]],
    shared: Optional[Callable[[str], bool]] = None,
    group: Optional[dist.ProcessGroup] = None,
    cast: Optional[Callable[[str, torch.dtype], torch.dtype]] = None,
    rows: Optional[Callable[[str, tuple[int, ...]], Optional[tuple[int, int]]]] = None,
) -> dict[str, torch.Tensor]:
    """Read whole tensors into fresh CPU memory, all files in parallel.

    ``cast(key, dtype)`` names the dtype ``key`` (stored as ``dtype``) is returned in. Each tensor is converted as it
    lands, so a checkpoint stored wider than the model never sits in memory whole.

    ``rows(key, shape)`` may return ``(start, count)``: only ``key[start : start + count]`` along dim 0 is read.

    Keys for which ``shared(key)`` holds must be byte-identical on every rank of ``group``, and every rank
    must call this together. When the group sits on one host, each such tensor is read from storage by
    one rank into a ``/dev/shm`` file, and every rank returns a copy-on-write view of it: the ranks share its pages
    until one writes to them.
    """
    # Where each key's bytes live, and the uninitialized tensor they are read into.
    out: dict[str, torch.Tensor] = {}
    src: dict[str, tuple[str, TensorEntry]] = {}
    for path, keys in keys_by_file.items():
        header = read_header(path)
        for key in keys:
            entry = header[key]
            window = rows(key, entry.shape) if rows is not None else None
            if window is not None:
                entry = _rows(entry, *window)
            src[key] = (path, entry)
            out[key] = torch.empty(entry.shape, dtype=entry.dtype if cast is None else cast(key, entry.dtype))
    # Without ``shared`` there is no collective; across hosts /dev/shm cannot be shared. Either way: plain reads.
    # Same-host groups also gather ``layout`` so every rank opens the same shm file.
    peers = _same_host_peers(group, _shared_layout(out, shared)) if shared is not None else None
    if peers is None:
        read_all([Read(path, e.offset, e.nbytes, e.dtype, out[key]) for key, (path, e) in src.items()])
        return out

    rank, size, leader_pid = peers
    # Every rank derives the same layout and owners from the same sorted key list, without communicating:
    # the shared tensors sit back to back in one /dev/shm file (``at[key]``), and ``owner[key]`` reads ``key``
    # from storage (largest first, each onto the rank with the fewest bytes so far).
    common = [k for k, *_ in _shared_layout(out, shared)]
    at, owner, load, total = {}, {}, [0] * size, 0
    for key in common:
        at[key] = total
        # 64-byte aligned, so every view sits aligned to its dtype.
        total = (total + _nbytes(out[key]) + 63) // 64 * 64
    for key in sorted(common, key=lambda k: -_nbytes(out[k])):
        owner[key] = load.index(min(load))
        load[owner[key]] += _nbytes(out[key])
    # The group leader's pid and the key list name the file, so every rank of the group opens the same one.
    digest = zlib.crc32("\n".join(common).encode())
    name = f"/dev/shm/magi2-st-{leader_pid}-{digest:08x}"
    fd = os.open(name, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        # Every rank holds fd past this join, so the name can go: the kernel frees the file when the last fd closes,
        # however the ranks exit.
        _join_or_raise(None, group)
        if rank == 0:
            os.unlink(name)
        err: BaseException | None = None
        try:
            os.ftruncate(fd, total)
            # Pass 1, from storage: this rank's own keys and the shared keys it owns; each owned shared tensor is
            # also written into the shm file once all of its bytes have landed.
            reads = []
            for key, (path, e) in src.items():
                if owner.get(key, rank) == rank:
                    publish = partial(_pwrite_at, fd, at[key]) if key in owner else None
                    reads.append(Read(path, e.offset, e.nbytes, e.dtype, out[key], publish))
            read_all(reads)
        except BaseException as e:  # noqa: BLE001 - joined across the group below
            err = e
        _join_or_raise(err, group)
        # Pass 2: every shared key becomes a view of the file, mapped private so a rank's write stays its own.
        err = None
        try:
            mm = mmap.mmap(fd, total, mmap.MAP_PRIVATE) if total else None
            for key in common:
                if _nbytes(out[key]):
                    view = torch.frombuffer(mm, dtype=out[key].dtype, count=out[key].numel(), offset=at[key])
                    out[key] = view.view(out[key].shape)
        except BaseException as e:  # noqa: BLE001 - joined across the group below
            err = e
        _join_or_raise(err, group)
    finally:
        os.close(fd)
        if rank == 0:
            with contextlib.suppress(FileNotFoundError):
                os.unlink(name)
    return out
