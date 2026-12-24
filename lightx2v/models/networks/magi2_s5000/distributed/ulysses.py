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


from typing import List, Optional, TypeVar

import torch
import torch.distributed as dist
from torch.utils._pytree import tree_map

from lightx2v.models.networks.magi2_s5000.distributed import psm

T = TypeVar("T")


def even_split_sizes(seq_len: int, cp_world_size: int) -> List[int]:
    """Ulysses shard sizes: as even as possible, the first ``seq_len % cp_world_size`` ranks hold one extra row."""
    if seq_len % cp_world_size == 0:
        return [seq_len // cp_world_size] * cp_world_size
    num_ranks_with_one_extra = seq_len % cp_world_size
    min_tokens_per_rank = (seq_len - num_ranks_with_one_extra) // cp_world_size
    return [min_tokens_per_rank + 1] * num_ranks_with_one_extra + [min_tokens_per_rank] * (
        cp_world_size - num_ranks_with_one_extra
    )


class UlyssesScheduler:
    """Splits the tensors of a nested structure along the sequence dimension over the cp group (``dispatch``) and
    gathers them back (``undispatch``); every tensor of one forward has the same sequence length."""

    def __init__(self):
        self._cp_split_sizes: Optional[List[int]] = None

    @property
    def cp_split_sizes(self) -> Optional[List[int]]:
        return self._cp_split_sizes

    def _dispatch(self, x: torch.Tensor) -> torch.Tensor:
        cp_split_sizes = even_split_sizes(x.shape[0], psm.get_world_size("cp"))
        if self._cp_split_sizes is not None:
            assert (
                self._cp_split_sizes == cp_split_sizes
            ), f"cp_split_sizes changed from {self._cp_split_sizes} to {cp_split_sizes}"
        self._cp_split_sizes = cp_split_sizes
        group = psm.get_parallel_group("cp")
        if group is None or dist.get_world_size(group) == 1:
            return x
        offset = sum(cp_split_sizes[: dist.get_rank(group)])
        return x[offset : offset + cp_split_sizes[dist.get_rank(group)]].contiguous()

    def _undispatch(self, x: torch.Tensor) -> torch.Tensor:
        group = psm.get_parallel_group("cp")
        if group is None or dist.get_world_size(group) == 1:
            return x
        x = x.contiguous()
        outputs = list(x.new_empty(sum(self._cp_split_sizes), *x.shape[1:]).split(self._cp_split_sizes))
        dist.all_gather(outputs, x, group=group)
        return torch.cat(outputs)

    def dispatch(self, tensors: T) -> T:
        return tree_map(self._dispatch, tensors)

    def undispatch(self, tensors: T) -> T:
        output = tree_map(self._undispatch, tensors)
        self._cp_split_sizes = None
        return output


_ULYSSES_SCHEDULER = UlyssesScheduler()


def ulysses_scheduler() -> UlyssesScheduler:
    return _ULYSSES_SCHEDULER
