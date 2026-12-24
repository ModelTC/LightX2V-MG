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

from typing import Optional

import torch


def seqlens2cu_seqlens(seqlens: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.pad(torch.cumsum(seqlens, dim=0), (1, 0))


class ModalityDispatcher:
    """The modality dispatcher.

    Differences from module/modality_dispatcher.py:
    - dispatch() has no @torch._dynamo.disable(), so it can be traced by Dynamo
    - _permute()/_inv_permute() have no side effects
    - no current_modality_mapping attribute (this model does not need it)
    """

    num_modalities: int

    permuted_modality_mapping: torch.Tensor
    modality_mapping: torch.Tensor
    permute_mapping: torch.Tensor
    inv_permute_mapping: torch.Tensor

    group_size: torch.Tensor
    cu_group_sizes: torch.Tensor
    expert_ranges: torch.Tensor
    # Rows per modality on the CP-8 rank holding this rank's rows (mHC K split), None to use this rank's own.
    split_rows: Optional[list[int]] = None

    @torch._dynamo.disable
    def __init__(self, modality_mapping: torch.Tensor, num_modalities: int):
        self.modality_mapping = modality_mapping
        self.num_modalities = num_modalities

        self.permute_mapping = torch.argsort(modality_mapping)
        self.inv_permute_mapping = torch.argsort(self.permute_mapping)
        self.permuted_modality_mapping = modality_mapping.index_select(0, self.permute_mapping)

        # Counted off the sorted mapping: torch_musa rejects bincount under deterministic mode.
        modality_ids = torch.arange(num_modalities + 1, dtype=modality_mapping.dtype, device=modality_mapping.device)
        self.group_size = torch.searchsorted(self.permuted_modality_mapping, modality_ids).diff().to(torch.int32)
        group_size_cpu = [int(x) for x in self.group_size.to("cpu").tolist()]

        # Carrier tensor: shape encodes per-modality token counts.  Only the
        # shape is ever read, so it lives on meta and owns no storage.
        # mark_unbacked prevents Dynamo from unifying symbols when some
        # modalities have 0 tokens (e.g. total == video when text=0).
        self._size_carrier = torch.empty(group_size_cpu, device="meta")
        if not torch.compiler.is_compiling():
            for i in range(num_modalities):
                torch._dynamo.decorators.mark_unbacked(self._size_carrier, i)

        self.cu_group_sizes = seqlens2cu_seqlens(self.group_size)

        end_indices = torch.cumsum(self.group_size, dim=0)
        start_indices = torch.cat(
            [torch.zeros(1, dtype=end_indices.dtype, device=end_indices.device), end_indices[:-1]], dim=0
        )
        self.expert_ranges = torch.stack([start_indices, end_indices], dim=1).to(torch.int32).cpu()

    @property
    def group_size_cpu(self) -> list[int]:
        return [self._size_carrier.shape[i] for i in range(self.num_modalities)]

    def dispatch(self, x: torch.Tensor) -> list[torch.Tensor]:
        return list(torch.split(x, self.group_size_cpu, dim=0))

    def undispatch(self, *processed_groups: torch.Tensor) -> torch.Tensor:
        return torch.cat(processed_groups, dim=0)

    def _permute(self, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(0, self.permute_mapping)

    def _inv_permute(self, x: torch.Tensor) -> torch.Tensor:
        return x.index_select(0, self.inv_permute_mapping)

    @staticmethod
    def inv_permute(x: torch.Tensor, inv_permute_mapping: torch.Tensor) -> torch.Tensor:
        """``_inv_permute`` by a mapping taken off the dispatcher before a compiled call: ``model_cpu_offload`` moves
        the call's args, the dispatcher's own mappings with them, to the host."""
        return x.index_select(0, inv_permute_mapping)
