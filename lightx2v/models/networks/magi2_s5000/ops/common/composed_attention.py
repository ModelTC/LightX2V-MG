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

"""Attention ops composed of other ops."""

from typing import Callable, Optional, Tuple

import torch

# (query [n, 1, Q, D], key / value [n, 1, K, D], scale) -> output [n, 1, Q, D], lse [n, 1, Q] fp32.
FlashAttention = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, float], Tuple[torch.Tensor, torch.Tensor]]


def gathered_index_sparse_attn(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rows: torch.Tensor,
    used: Optional[torch.Tensor],
    *,
    flash: FlashAttention,
    key_rows: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``index_sparse_attn`` as ``flash`` over each block's gathered keys, blocks batched up to ``key_rows`` keys a
    call to bound the key / value copies."""
    blocks, _, dim = query.shape
    keys = rows.shape[1]
    if blocks == 0 or keys == 0:
        # Nothing to attend: an lse of -inf, which the lse merges take as no contribution whatever the output holds.
        lse = query.new_full(query.shape[:2], float("-inf"), dtype=torch.float32)
        return query.new_zeros(*query.shape[:2], value.shape[-1]), lse
    if used is not None:
        # Blocks of unequal key counts have nothing to batch on, so they go one a call.
        parts = [
            gathered_index_sparse_attn(query[b : b + 1], key, value, rows[b : b + 1, :n], None, flash=flash, key_rows=key_rows)
            for b, n in enumerate(used.tolist())
        ]
        return torch.cat([out for out, _ in parts]), torch.cat([lse for _, lse in parts])
    output = torch.empty(*query.shape[:2], value.shape[-1], dtype=query.dtype, device=query.device)
    output_lse = query.new_empty(query.shape[:2], dtype=torch.float32)
    step = max(1, key_rows // keys)
    for start in range(0, blocks, step):
        end = min(start + step, blocks)
        index = rows[start:end].reshape(-1).long()
        k, v = (t.index_select(0, index).view(end - start, 1, keys, t.shape[-1]) for t in (key, value))
        out, lse = flash(query[start:end].unsqueeze(1), k, v, dim**-0.5)
        output[start:end], output_lse[start:end] = out[:, 0], lse[:, 0]
    return output, output_lse
