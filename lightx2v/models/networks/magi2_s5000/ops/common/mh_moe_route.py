# Copyright (c) 2025-2026 SandAI. All Rights Reserved.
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

"""Torch reference for multi-head MoE routing: per-head top-k, and its CSR packing for the expert kernels."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def torch_mh_moe_topk(
    router_logits: torch.Tensor, top_k: int, *, score_func: str, expert_bias: Optional[torch.Tensor], route_norm: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-head top-k over ``router_logits`` (H, S, E); ``expert_bias`` (H, E) steers selection only, not the probs."""
    if score_func == "softmax":
        scores = F.softmax(router_logits, dim=-1)
    elif score_func == "sigmoid":
        scores = torch.sigmoid(router_logits)
    else:
        raise ValueError(f"Unknown score_func: {score_func}")
    biased = scores if expert_bias is None else scores + expert_bias.unsqueeze(1)
    topk_indices = biased.topk(top_k, dim=-1).indices
    topk_probs = scores.gather(-1, topk_indices)
    if route_norm:
        topk_probs = F.normalize(topk_probs, p=1, dim=-1, eps=1e-12)
    return topk_probs, topk_indices


def as_per_head_expert_ids(topk_indices: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Normalize expert ids to per-head ``[0, E)``.

    ``compute_topk_probs_and_indices`` (Triton) returns local ids in ``[0, E)``.
    ``flash_mh_moe_global_sort`` always adds ``head * E``. Passing already-global
    ids ``[0, H*E)`` a second time overflows the CSR scatter.
    """
    if topk_indices.numel() == 0:
        return topk_indices
    h = topk_indices.shape[0]
    mx = int(topk_indices.max())
    if mx < num_experts:
        return topk_indices
    head_offset = torch.arange(h, device=topk_indices.device, dtype=topk_indices.dtype).view(h, 1, 1) * num_experts
    local = topk_indices - head_offset
    if int(local.min()) < 0 or int(local.max()) >= num_experts:
        raise ValueError(
            f"topk_indices must be per-head [0, {num_experts}) or global "
            f"[0, {h * num_experts}); got [{int(topk_indices.min())}, {mx}]"
        )
    return local


def flash_mh_moe_global_sort(
    topk_probs: torch.Tensor,
    topk_indices: torch.Tensor,
    num_experts: int,
    *,
    with_order: bool = False,
    per_head_ids: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Map per-head (or global) expert ids to CSR ``(gather_ids, probs, offsets)``, plus the sort permutation of the
    flat ``(head, token, k)`` routes when ``with_order``. ``per_head_ids``: the caller's ids are known to be per-head
    ``[0, E)`` (both ``mh_moe_topk`` paths), which skips the range check and its host sync."""
    if not per_head_ids:
        topk_indices = as_per_head_expert_ids(topk_indices, num_experts)
    h, s, k = topk_indices.shape
    e = num_experts
    device = topk_indices.device

    head_offset = torch.arange(h, device=device).view(h, 1, 1) * e
    global_indices = topk_indices + head_offset

    flat_indices = global_indices.reshape(-1)
    flat_probs = topk_probs.reshape(-1)
    flat_token_ids = torch.arange(s, device=device).view(1, s, 1).expand(h, s, k).reshape(-1)

    # A radix sort makes one pass per key byte: int16 ids take 2 to int64's 8 (torch_musa, 3.5x faster at 393216 rows).
    key_dtype = torch.int16 if h * e <= torch.iinfo(torch.int16).max else torch.int32
    sorted_order = flat_indices.to(key_dtype).argsort(stable=True)
    gather_ids = flat_token_ids[sorted_order].to(torch.int32)
    probs_sorted = flat_probs[sorted_order].float()

    # Counting the sorted ids by scatter_add_ serializes millions of routed rows on h * e atomic counters; a
    # search for each expert's first row is contention-free and gives the CSR offsets directly.
    expert_offsets = torch.searchsorted(flat_indices[sorted_order], torch.arange(h * e + 1, device=device))

    if with_order:
        return gather_ids, probs_sorted, expert_offsets, sorted_order
    return gather_ids, probs_sorted, expert_offsets
