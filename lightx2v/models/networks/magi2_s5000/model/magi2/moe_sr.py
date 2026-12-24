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

"""The MAGI-2 MoE SR: the MAGI-2 model with window_dsa attention in every layer (a tile indexer
per layer) and a learned type vector on its low-resolution condition tokens."""

import contextlib
from typing import Iterator, Optional

import torch
from torch import nn

from lightx2v.models.networks.magi2_s5000.config import MoeSrModelConfig
from lightx2v.models.networks.magi2_s5000.distributed import psm
from lightx2v.models.networks.magi2_s5000.distributed.ulysses import ulysses_scheduler

from .modeling import PreAdapter, TokenLayout, Transformer, VarlenHandler
from .window_dsa import PackedWindowDSAKey, WindowDSAKey

class LRConditionPreAdapter(PreAdapter):
    """Adds the learned ``lr_type_embedding`` to the embedded LR condition rows of the call's
    :meth:`lr_cond_rows` scope."""

    def __init__(self, config) -> None:
        super().__init__(config)
        self.lr_type_embedding = nn.Parameter(torch.zeros(self.adapter_dim, dtype=torch.float32))
        self._lr_cond_mask: Optional[torch.Tensor] = None

    @contextlib.contextmanager
    def lr_cond_rows(self, mask: torch.Tensor) -> Iterator[None]:
        """``mask`` [this rank's tokens] bool: the LR condition rows of the forward calls inside."""
        self._lr_cond_mask = mask
        try:
            yield
        finally:
            self._lr_cond_mask = None

    def _video_extra(self) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self._lr_cond_mask is None:
            return None, None
        return self.lr_type_embedding, self._lr_cond_mask


class MoeSrTransformer(Transformer):
    pre_adapter_cls = LRConditionPreAdapter

    def __init__(self, model_config: MoeSrModelConfig) -> None:
        super().__init__(model_config)
        # The ep-edp sizes the experts were built and sharded for, which may differ from Base's (MAGI2_SR_EP_SIZE).
        self._ep_edp_sizes = (psm.get_world_size("ep"), psm.get_world_size("edp"))

    def forward(
        self,
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        modality_mapping: torch.Tensor,
        varlen_handler: VarlenHandler,
        time_token_sequence: Optional[torch.Tensor] = None,
        x_dispatched: bool = False,
        *,
        lr_cond_mask: torch.Tensor,
        window_dsa_key: WindowDSAKey,
    ) -> torch.Tensor:
        with self.request_scope(lr_cond_mask, window_dsa_key):
            return super().forward(x, coords_mapping, modality_mapping, varlen_handler, time_token_sequence, x_dispatched)

    def run_block(
        self, hidden: torch.Tensor, rope: torch.Tensor, layout: TokenLayout, varlen_handler: VarlenHandler
    ) -> torch.Tensor:
        # The MoE all-to-alls take the "ep" group, which must be this model's, not the base's.
        with psm.mesh_scope("ep-edp", list(self._ep_edp_sizes)):
            return super().run_block(hidden, rope, layout, varlen_handler)

    @contextlib.contextmanager
    def request_scope(self, lr_cond_mask: torch.Tensor, window_dsa_key: WindowDSAKey) -> Iterator[None]:
        """The request's LR condition rows and attention plan (both from ``MoeSrDataProxy``), around the steps
        of one forward: ``lr_cond_mask`` [tokens] bool over the whole sequence, ``window_dsa_key`` the plan."""
        lr_rows = contextlib.nullcontext()
        if hasattr(self, "pre_adapter"):
            lr_rows = self.pre_adapter.lr_cond_rows(ulysses_scheduler().dispatch(lr_cond_mask.to(torch.uint8)).bool())
        with lr_rows, self.window_dsa_scope(PackedWindowDSAKey.single(window_dsa_key)):
            yield
