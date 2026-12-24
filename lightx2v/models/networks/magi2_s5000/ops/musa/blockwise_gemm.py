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

"""FP8 GEMM per modality group on MATE's blockwise DeepGEMM, for an activation scaled every 128 columns of K."""

import torch
from mate import deep_gemm


from ..common.fp8_rowwise_gemm import split_rowwise_groups

_BLOCK = 128
_RECIPE = (1, _BLOCK, _BLOCK)

def mate_fp8_blockwise_grouped_gemm(
    x_fp8: torch.Tensor,
    block_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_sizes: list[int],
    out_features: int,
) -> torch.Tensor:
    """Each group's ``fp8_gemm_nt`` writes straight into its rows of one output, so the output is held once."""
    groups = split_rowwise_groups(x_fp8, block_scale, weight, weight_scale, None, group_sizes, out_features)
    out = torch.empty((groups.rows, out_features), device=x_fp8.device, dtype=torch.bfloat16)
    for (start, end), x, scale, weight_group, scales in zip(
        groups.token_ranges, groups.x, groups.row_scale, groups.weight, groups.weight_scale
    ):
        deep_gemm.fp8_gemm_nt((x, scale), (weight_group, scales), out[start:end], recipe=_RECIPE)
    return out
