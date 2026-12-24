"""Opt-in section timing (MAGI2_SECTION_TIMING=1): device-synchronized wall time per named section, summed per
denoise step and printed by rank 0. The synchronizations remove overlap, so totals are a breakdown, not a speed."""

import contextlib
import os
import time
from collections import defaultdict

ENABLED = os.environ.get("MAGI2_SECTION_TIMING") == "1"
_total: dict[str, float] = defaultdict(float)
_count: dict[str, int] = defaultdict(int)
# Set by the torch profiler wrapper (pipeline/base.py) while a step is profiled: sections become trace labels.
LABEL_IN_PROFILE = [False]


@contextlib.contextmanager
def section(name: str):
    if not ENABLED:
        if LABEL_IN_PROFILE[0]:
            import torch

            with torch.profiler.record_function(name):
                yield
        else:
            yield
        return
    from .accelerator import PLATFORM

    PLATFORM.synchronize()
    start = time.perf_counter()
    try:
        yield
    finally:
        PLATFORM.synchronize()
        _total[name] += time.perf_counter() - start
        _count[name] += 1


def flush(label: str) -> None:
    """Print and reset the sums (rank 0); nested sections are listed separately, not added up."""
    if not ENABLED or not _total:
        return
    from .logger import print_rank_0

    parts = " ".join(f"{k}={v:.2f}s/{_count[k]}" for k, v in sorted(_total.items(), key=lambda kv: -kv[1]))
    print_rank_0(f"[sections {label}] {parts}")
    _total.clear()
    _count.clear()
