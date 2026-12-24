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
import time


class StepTimer:
    """Per-step progress log, in place of tqdm for non-interactive runs."""

    __slots__ = ("_label", "_total", "_t0", "_t_prev")

    def __init__(self, label: str, total: int):
        self._label = label
        self._total = total
        self._t0 = time.perf_counter()
        self._t_prev = self._t0

    def step(self, i: int) -> None:
        from lightx2v.models.networks.magi2_s5000.common.logger import print_rank_0

        now = time.perf_counter()
        elapsed = now - self._t0
        this_step = now - self._t_prev
        self._t_prev = now
        per_step = elapsed / i
        remaining = per_step * (self._total - i)
        from lightx2v.models.networks.magi2_s5000.common.section_timer import flush

        flush(f"{self._label} step {i}")
        print_rank_0(
            f"[{self._label}] step {i}/{self._total}"
            f"  {per_step:.2f}s/step  thisstep={this_step:.2f}s"
            f"  total_elapsed={elapsed:.1f}s  remaining={remaining:.1f}s"
        )
