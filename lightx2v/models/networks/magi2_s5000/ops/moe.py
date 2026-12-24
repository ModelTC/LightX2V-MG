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

from typing import Mapping

import torch

from .musa.mate_moe import _W8A8_MAX_ROWS, convert_w8a8_moe_layout_to_mate_, mate_mh_moe_w8a8_static
from .musa.mh_moe_route import musa_mh_moe_topk
from .musa.router_logits import musa_mh_moe_router_logits



def mh_moe_topk(
    router_logits: torch.Tensor, top_k: int, *, score_func: str, expert_bias: "torch.Tensor | None", route_norm: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head top-k routing: ``router_logits`` (H, S, E) -> probs, per-head expert ids, both (H, S, top_k)."""
    return musa_mh_moe_topk(router_logits, top_k, score_func=score_func, expert_bias=expert_bias, route_norm=route_norm)


def mh_moe_router_logits(x_heads: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """The router's logits: tokens ``x_heads`` (S, H, D) against the router ``gate`` (H, E, D) fp32 -> (H, S, E)
    fp32, the per-head score of every expert. On the tensor cores (MATE on MUSA, Triton on CUDA); each kernel leaves
    what it does not take to the reference."""
    return musa_mh_moe_router_logits(x_heads, gate)


def prepare_mh_moe_w8a8_(state: Mapping[str, torch.Tensor]) -> None:
    """Reorder ``state["Wgu_fp8"]`` and ``state["Wd_fp8"]`` in place, from the checkpoint's byte order into the one
    :func:`mh_moe_w8a8_experts` reads; storage, shapes and scales are untouched."""
    convert_w8a8_moe_layout_to_mate_(state)


def mh_moe_w8a8_experts(
    x: torch.Tensor,
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    Wgu_fp8: torch.Tensor,
    Wd_fp8: torch.Tensor,
    div_x: torch.Tensor,
    out_g: torch.Tensor,
    out_u: torch.Tensor,
    mul_h: torch.Tensor,
    out_d: torch.Tensor,
    *,
    num_experts: int,
) -> torch.Tensor:
    """SmoothQuant static W8A8 multi-head MoE experts on routed tokens ``x`` (tokens, heads, d_head), whose FP8
    weights :func:`prepare_mh_moe_w8a8_` has laid out."""
    return mate_mh_moe_w8a8_static(
        x, topk_probs, topk_indices, Wgu_fp8, Wd_fp8, div_x, out_g, out_u, mul_h, out_d, num_experts=num_experts
    )


def mh_moe_w8a8_max_rows() -> int:
    """The most routed rows :func:`mh_moe_w8a8_experts` takes in one call within a bounded workspace."""
    return _W8A8_MAX_ROWS
