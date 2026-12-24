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

"""FP8 GEMM entries."""

from typing import Optional

import torch

from .common.fp8_rowwise_gemm import torch_fp8_rowwise_grouped_gemm
from .musa.blockwise_gemm import mate_fp8_blockwise_grouped_gemm



def fp8_rowwise_grouped_gemm(
    x_fp8: torch.Tensor,
    row_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
    group_sizes: list[int],
    out_features: int,
) -> torch.Tensor:
    """Row-wise scaled FP8 GEMM per modality group, bf16 out.

    ``x_fp8`` (tokens, K) rows grouped by modality with fp32 ``row_scale`` (tokens,); ``weight`` (groups * N, K) FP8
    with fp32 ``weight_scale`` (groups, N); ``bias`` (groups * N,) or None; ``group_sizes`` rows per group, empty
    groups allowed. Returns (tokens, N) bf16.
    """
    return torch_fp8_rowwise_grouped_gemm(x_fp8, row_scale, weight, weight_scale, bias, group_sizes, out_features)


def fp8_blockwise_grouped_gemm(
    x_fp8: torch.Tensor,
    block_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    group_sizes: list[int],
    out_features: int,
) -> torch.Tensor:
    """:func:`fp8_rowwise_grouped_gemm` for an activation scaled every 128 columns of K, bf16 out.

    ``x_fp8`` (tokens, K) rows grouped by modality with fp32 ``block_scale`` (tokens, K / 128); ``weight``
    (groups * N, K) FP8 with fp32 ``weight_scale`` (groups, N / 128, K / 128); ``group_sizes`` rows per group, empty
    groups allowed. Returns (tokens, N) bf16.
    """
    return mate_fp8_blockwise_grouped_gemm(x_fp8, block_scale, weight, weight_scale, group_sizes, out_features)
