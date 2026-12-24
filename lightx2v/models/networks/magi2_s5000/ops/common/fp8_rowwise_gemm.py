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

"""Row-wise scaled FP8 GEMM per modality group on torch's ``_scaled_mm``, and the group split its providers share."""

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class RowwiseGroups:
    """The non-empty groups of a grouped row-wise GEMM, as views of its operands."""

    rows: int
    token_ranges: list[tuple[int, int]] = field(default_factory=list)
    x: list[torch.Tensor] = field(default_factory=list)
    weight: list[torch.Tensor] = field(default_factory=list)
    row_scale: list[torch.Tensor] = field(default_factory=list)
    weight_scale: list[torch.Tensor] = field(default_factory=list)
    bias: list[torch.Tensor] = field(default_factory=list)


def split_rowwise_groups(
    x_fp8: torch.Tensor,
    row_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    group_sizes: list[int],
    out_features: int,
) -> RowwiseGroups:
    groups = RowwiseGroups(rows=sum(group_sizes))
    token_start = 0
    for group_idx, token_count in enumerate(group_sizes):
        token_end = token_start + token_count
        if token_count > 0:
            weight_start = group_idx * out_features
            weight_end = weight_start + out_features
            groups.token_ranges.append((token_start, token_end))
            groups.x.append(x_fp8[token_start:token_end])
            groups.weight.append(weight[weight_start:weight_end])
            groups.row_scale.append(row_scale[token_start:token_end])
            groups.weight_scale.append(weight_scale[group_idx])
            if bias is not None:
                groups.bias.append(bias[weight_start:weight_end])
        token_start = token_end
    return groups


def torch_fp8_rowwise_grouped_gemm(
    x_fp8: torch.Tensor,
    row_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    group_sizes: list[int],
    out_features: int,
) -> torch.Tensor:
    """Each group's ``_scaled_mm`` writes straight into its rows of one output, so the output is held once."""
    groups = split_rowwise_groups(x_fp8, row_scale, weight, weight_scale, bias, group_sizes, out_features)
    out = torch.empty((groups.rows, out_features), device=x_fp8.device, dtype=torch.bfloat16)
    for (start, end), weight_group, weight_scales, group_bias in zip(
        groups.token_ranges, groups.weight, groups.weight_scale, groups.bias or [None] * len(groups.token_ranges)
    ):
        rows = out[start:end]
        torch._scaled_mm(
            x_fp8[start:end],
            weight_group.t(),
            scale_a=row_scale[start:end, None].contiguous(),
            scale_b=weight_scales[None, :].contiguous(),
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
            out=rows,
        )
        if group_bias is not None:
            rows.add_(group_bias)
    return out
