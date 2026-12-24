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

import math
from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from lightx2v.models.networks.magi2_s5000.ops.common.rms_norm import rms_norm



def _maybe_gather(input: torch.Tensor, gather_ids: Optional[torch.Tensor]) -> torch.Tensor:
    if gather_ids is None:
        return input
    gather_ids = gather_ids.to(input.device)
    if gather_ids.dim() == 1:
        return input.index_select(0, gather_ids)
    return torch.gather(input, 0, gather_ids)


def _expand_grouped_bias(bias: torch.Tensor, m_splits: list[int]) -> torch.Tensor:
    chunks = []
    for expert_idx, split in enumerate(m_splits):
        if split > 0:
            chunks.append(bias[expert_idx].expand(split, -1))
    return torch.cat(chunks, dim=0) if chunks else bias.new_empty((0, bias.size(-1)))


def _m_splits_from(cu_seqlens: Optional[torch.Tensor], m_splits: Optional[list[int] | torch.Tensor]) -> list[int]:
    if isinstance(m_splits, torch.Tensor):
        return [int(v) for v in m_splits.detach().cpu().tolist()]
    if m_splits is not None:
        return [int(v) for v in m_splits]
    if cu_seqlens is None:
        raise ValueError("m_splits or cu_seqlens is required for grouped linear")
    return [int(v) for v in torch.diff(cu_seqlens).detach().cpu().tolist()]


def _grouped_linear_into_rows(
    ordered_input: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor], m_splits: list[int]
) -> torch.Tensor:
    """One GEMM per non-empty group, each writing its row slice of the output; no autograd (``out=``)."""
    out = ordered_input.new_empty((ordered_input.size(0), weight.size(1)))
    for i, (chunk, out_rows) in enumerate(zip(ordered_input.split(m_splits), out.split(m_splits))):
        if chunk.size(0) == 0:
            continue
        if bias is None:
            torch.mm(chunk, weight[i].t(), out=out_rows)
        else:
            torch.addmm(bias[i], chunk, weight[i].t(), out=out_rows)
    return out


class GroupedLinearBase(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_experts: int = 1,
        num_patterns: int = 1,
        bias: bool = False,
        device=None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_experts = num_experts
        self.num_patterns = num_patterns
        self.weight = nn.Parameter(torch.empty(num_experts * out_features, in_features, device=device, dtype=dtype))
        if bias:
            self.bias = nn.Parameter(torch.empty(num_experts * out_features, device=device, dtype=dtype))
        else:
            self.register_parameter("bias", None)

    def forward(
        self,
        input: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        m_splits: Optional[list[int]] = None,
        gather_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        weight = self.weight.view(self.num_experts, self.out_features, self.in_features)
        bias = self.bias.view(self.num_experts, self.out_features) if self.bias is not None else None
        if self.num_experts == 1:
            return F.linear(input, weight[0], None if bias is None else bias[0])
        m_splits = _m_splits_from(cu_seqlens, m_splits)
        return _grouped_linear_into_rows(_maybe_gather(input, gather_ids), weight, bias, m_splits)


from .modality_dispatcher import ModalityDispatcher


class MultiModalityRMSNorm(nn.Module):
    """RMSNorm over the last ``dim`` features of ``num_patterns`` heads, by each token's modality weight."""

    __constants__ = ["dim", "eps", "num_modality"]
    dim: int
    eps: float
    num_modality: int

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        device: torch.device | None = None,
        num_modality: int = 1,
        num_patterns: int = 1,
        out_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.num_modality = num_modality
        self.num_patterns = num_patterns
        self.out_dtype = out_dtype
        self.weight_bias = 1.0

        self.weight = torch.nn.Parameter(torch.zeros(num_patterns * dim * num_modality, device=device, dtype=torch.float32))

    def forward(self, x: torch.Tensor, modality_dispatcher: Optional[ModalityDispatcher] = None) -> torch.Tensor:
        cu_group_sizes = modality_dispatcher.cu_group_sizes if self.num_modality > 1 else None
        heads = x.view(x.shape[0], math.prod(x.shape[1:]) // (self.num_patterns * self.dim), self.num_patterns, self.dim)
        weight = self.weight.view(self.num_modality, self.num_patterns, self.dim)
        out = rms_norm(heads, weight, cu_group_sizes, self.weight_bias, self.eps, self.out_dtype or x.dtype)
        return out.view_as(x)


class CustomGroupedLinear(GroupedLinearBase):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_experts: int,
        num_patterns: int,
        num_layers_for_initialization: int,
        bias: bool = False,
        device=None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(
            in_features=in_features,
            out_features=out_features,
            num_experts=num_experts,
            num_patterns=num_patterns,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def forward(
        self,
        input: torch.Tensor,
        modality_dispatcher: Optional[Union[ModalityDispatcher, list[int]]] = None,
        gather_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(modality_dispatcher, ModalityDispatcher):
            m_splits = modality_dispatcher.group_size_cpu
            cu_seqlens = modality_dispatcher.cu_group_sizes
        elif isinstance(modality_dispatcher, torch.Tensor):
            m_splits = modality_dispatcher.tolist()
            cu_seqlens = None
        elif isinstance(modality_dispatcher, list):
            m_splits = modality_dispatcher
            cu_seqlens = None
        else:  # fall back to base linear which does not need split infos
            m_splits = None
            cu_seqlens = None

        return super().forward(input=input, cu_seqlens=cu_seqlens, m_splits=m_splits, gather_ids=gather_ids)


def create_linear(
    in_features: int,
    out_features: int,
    num_layers: int = 1,
    num_experts: int = 1,
    num_patterns: int = 1,
    bias: bool = True,
    device=None,
    dtype: torch.dtype | None = None,
) -> CustomGroupedLinear:
    return CustomGroupedLinear(
        in_features=in_features,
        out_features=out_features,
        num_experts=num_experts,
        num_patterns=num_patterns,
        num_layers_for_initialization=num_layers,
        bias=bias,
        device=device,
        dtype=dtype,
    )
