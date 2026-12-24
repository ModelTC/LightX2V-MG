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

from typing import Optional

import torch

from .musa.gate_up_swiglu7_fp8 import gate_up_swiglu7, pack


def pack_swiglu7_up_gate_fp8(up_gate_weight: torch.Tensor, experts: int) -> Optional[torch.Tensor]:
    """A W8A8 ``up_gate_weight`` (experts * 2 * intermediate, hidden), gate/linear interleaved, reordered once after
    load for ``packed_swiglu7_gate_up_fp8``; None where the weight's shape has no such kernel."""
    return pack(up_gate_weight, experts)


def packed_swiglu7_gate_up_fp8(
    x_fp8: torch.Tensor,
    row_scale: torch.Tensor,
    up_gate_weight: torch.Tensor,
    weight_scale: torch.Tensor,
    inv_div_scale: torch.Tensor,
    input_scale: torch.Tensor,
    group_sizes: Optional[list[int]],
    intermediate: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 ``swiglu7(x_fp8 @ up_gate.T)`` on a ``pack_swiglu7_up_gate_fp8`` weight, with host-side rows per group:
    *x_fp8* (tokens, hidden) per-token quantized with *row_scale* (tokens,) and *weight_scale* (experts,), the hidden
    divided by *inv_div_scale* (experts, intermediate) and quantized a row and 128 columns at a time.

    Returns the FP8 hidden and its (tokens, intermediate / 128) scales, the latter already carrying the static
    *input_scale* (experts,) of the projection that reads them.
    """
    return gate_up_swiglu7(
        x_fp8, row_scale, up_gate_weight, weight_scale, inv_div_scale, input_scale, group_sizes, intermediate
    )
