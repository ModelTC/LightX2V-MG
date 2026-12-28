# SPDX-License-Identifier: Apache-2.0
"""Optional low-overhead device-side stage timer for MAGI-2 DiT blocks.

Enabled only when ``MAGI2_STAGE_TIMER=1`` and only on global rank 0.  Each
``stage_timer(name)`` records a pair of NPU stream events (async, no host sync)
around the wrapped call and appends it to an in-memory list; ``flush_stage_timers``
sums the elapsed times after the runner's per-step ``ProfilingContext4DebugL1``
has already synchronised the device and logs one line per DiT step.  Overhead is
two async event records per wrapped call.
"""

from __future__ import annotations

import contextlib
import os

import torch

ENABLED = os.environ.get("MAGI2_STAGE_TIMER", "0") == "1"
_rank0: bool | None = None
_events: list[tuple[str, object, object]] = []


def _is_rank0() -> bool:
    global _rank0
    if _rank0 is None:
        if os.environ.get("MAGI2_STAGE_TIMER_ALL", "0") == "1":
            _rank0 = True
            return _rank0
        try:
            import torch.distributed as dist

            _rank0 = (not dist.is_initialized()) or dist.get_rank() == 0
        except Exception:
            _rank0 = True
    return _rank0


@contextlib.contextmanager
def stage_timer(name: str):
    if not ENABLED or not _is_rank0() or not torch.npu.is_available():
        yield
        return
    start = torch.npu.Event(enable_timing=True)
    end = torch.npu.Event(enable_timing=True)
    start.record()
    try:
        yield
    finally:
        end.record()
        _events.append((name, start, end))


def flush_stage_timers(step_idx: int | None = None) -> None:
    if not _events:
        return
    try:
        torch.npu.synchronize()
    except Exception:
        pass
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for name, start, end in _events:
        try:
            ms = float(start.elapsed_time(end))
        except Exception:
            continue
        totals[name] = totals.get(name, 0.0) + ms
        counts[name] = counts.get(name, 0) + 1
    _events.clear()
    if not totals:
        return
    from loguru import logger

    ordered = sorted(totals)
    parts = [f"{k}={totals[k]:.3f}ms" for k in ordered]
    total = sum(totals.values())
    rank = os.environ.get("RANK", "0")
    logger.info("[StageTimer] Rank {} - step={} calls={} total={:.3f}ms {}".format(rank, step_idx, counts[ordered[0]], total, " ".join(parts)))
