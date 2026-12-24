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

"""The torch chain behind ``inference.ops.attention``'s lse merges, one op at a time.

Softmax over a union of key sets is its parts weighted by ``exp(lse - logaddexp)``. A part with no keys at all
weighs nothing and need not have produced a number, so it is masked rather than multiplied by its zero weight.
"""

from typing import Tuple

import torch


def torch_lse_merge_rows_(
    out_a: torch.Tensor, lse_a: torch.Tensor, rows: torch.Tensor, out_b: torch.Tensor, lse_b: torch.Tensor
) -> None:
    lse = torch.stack([lse_a.index_select(0, rows).float(), lse_b.float()])
    merged = torch.logsumexp(lse, dim=0)
    weight = torch.where(torch.isfinite(lse), torch.exp(lse - merged), 0.0)[..., None]
    both = torch.stack([out_a.index_select(0, rows).float(), out_b.float()])
    out_a.index_copy_(0, rows, torch.where(weight != 0, weight * both, 0.0).sum(0).to(out_a.dtype))


def torch_paired_lse_merge(
    out_a: torch.Tensor, lse_a: torch.Tensor, out_b: torch.Tensor, lse_b: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    lse = torch.logaddexp(lse_a, lse_b)
    finite = [torch.isfinite(it)[..., None] for it in (lse_a, lse_b)]
    out = torch.where(finite[0], torch.exp(lse_a - lse)[..., None] * out_a.float(), 0.0) + torch.where(
        finite[1], torch.exp(lse_b - lse)[..., None] * out_b.float(), 0.0
    )
    pairs, groups = out_a.shape[0], out_a.shape[1]
    out = out.to(out_a.dtype).transpose(1, 2).reshape(2 * pairs * groups, *out_a.shape[3:])
    return out, lse.transpose(1, 2).reshape(2 * pairs * groups, lse_a.shape[-1])


def torch_paired_lse_merge_rows_(
    out_a: torch.Tensor,
    lse_a: torch.Tensor,
    rows: torch.Tensor,
    tile_rows: torch.Tensor,
    tile: int,
    out_s: torch.Tensor,
    lse_s: torch.Tensor,
    out_p: torch.Tensor,
    lse_p: torch.Tensor,
) -> None:
    out, lse = torch_paired_lse_merge(out_s, lse_s, out_p, lse_p)
    G, (H, D) = out_s.shape[1], out_a.shape[1:]
    C, hpg = out.shape[0] // G, H // G
    out = out[:, : tile * hpg].reshape(C, G, tile, hpg, D).permute(0, 2, 1, 3, 4).reshape(C * tile, H, D)
    lse = lse[:, : tile * hpg].reshape(C, G, tile, hpg).permute(0, 2, 1, 3).reshape(C * tile, H)
    torch_lse_merge_rows_(out_a, lse_a, rows, out.index_select(0, tile_rows), lse.index_select(0, tile_rows))
