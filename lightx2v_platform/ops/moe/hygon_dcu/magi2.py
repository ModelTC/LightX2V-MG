# SPDX-License-Identifier: Apache-2.0
"""Bounded BF16 expert batches for the MAGI-2 MoE on Hygon DCUs."""

from collections.abc import Callable

import torch

# At intermediate size 2048 the largest gate/up GEMM produces 64 MiB.
# Bound the weight gathers separately for many lightly loaded experts.
_MAX_ROWS = 8192
_MAX_EXPERTS = 16


def _plan(counts: list[int]):
    """Pack similarly sized experts together and map sorted routes to padded rows."""
    active = sorted((i for i, n in enumerate(counts) if n), key=lambda i: -counts[i])
    shifts = []
    total = 0
    for n in counts:
        shifts.append(-total)
        total += n

    batches = []
    packed = i = 0
    while i < len(active):
        expert = active[i]
        n = counts[expert]
        if n > _MAX_ROWS:
            # Consecutive tiles of a hot expert share one displacement.
            shifts[expert] += packed
            for start in range(0, n, _MAX_ROWS):
                height = min(_MAX_ROWS, n - start)
                batches.append((packed, height, [expert]))
                packed += height
            i += 1
            continue

        height = (n + 15) // 16 * 16 if n >= 128 else n
        end = i + 1
        limit = min(len(active), i + _MAX_EXPERTS, i + _MAX_ROWS // height)
        while end < limit and counts[active[end]] * 5 >= 4 * n:
            end += 1
        group = active[i:end]
        batches.append((packed, height, group))
        for expert in group:
            shifts[expert] += packed
            packed += height
        i = end
    return batches, shifts, packed


def _weights(weight: torch.Tensor, group: list[int]) -> torch.Tensor:
    if len(group) == 1:
        return weight.narrow(0, group[0], 1)
    # Device slices avoid a host-to-device index transfer for each group.
    return torch.cat([weight.narrow(0, i, 1) for i in group])


@torch.no_grad()
def batched_experts(
    gathered: torch.Tensor,
    sorted_ids: torch.Tensor,
    counts: list[int],
    w13: torch.Tensor,
    w2: torch.Tensor,
    activation: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Apply one local head's interleaved gate/up and down projections in route order."""
    batches, shifts, length = _plan(counts)
    positions = sorted_ids.new_tensor(shifts).index_select(0, sorted_ids)
    positions.add_(torch.arange(sorted_ids.numel(), device=sorted_ids.device))
    packed = gathered.new_zeros(length, gathered.shape[-1])
    packed.index_copy_(0, positions, gathered)
    for offset, height, group in batches:
        rows = packed.narrow(0, offset, height * len(group)).view(len(group), height, -1)
        hidden = activation(torch.bmm(rows, _weights(w13, group).transpose(1, 2)))
        # Reuse the input buffer once the first GEMM finishes on this stream.
        torch.bmm(hidden, _weights(w2, group).transpose(1, 2), out=rows)
        del hidden
    return packed.index_select(0, positions)
