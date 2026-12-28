# SPDX-License-Identifier: Apache-2.0
"""Bounded BF16 expert batches for the MAGI-2 MoE on Hygon DCUs."""

import os
from collections.abc import Callable

import torch
from loguru import logger

# At intermediate size 2048 the largest gate/up GEMM produces 64 MiB.
# Bound the weight gathers separately for many lightly loaded experts.
_MAX_ROWS = 8192
_MAX_EXPERTS = 16
_FUSED_ACT_STATUS: dict[tuple[torch.device, int], bool] = {}


def _checked_swiglu(x, reference, fused):
    """Check the first interleaved activation per device and width before trusting the DTK kernel."""
    key = (x.device, x.shape[-1])
    enabled = _FUSED_ACT_STATUS.get(key)
    if enabled is False:
        return reference(x)
    try:
        out = fused(x)
        if enabled is None:
            # Sample at most 128 rows. Both functions use adjacent gate/up pairs,
            # FP32 clamping and sigmoid, then round to BF16 before the down GEMM.
            if out.shape != (*x.shape[:-1], x.shape[-1] // 2) or out.dtype != x.dtype:
                raise ValueError("unexpected fused activation shape or dtype")
            rows = x.flatten(0, -2)
            stride = (rows.size(0) + 127) // 128
            expected = reference(rows[::stride])
            if not torch.allclose(out.flatten(0, -2)[::stride], expected, rtol=torch.finfo(x.dtype).eps, atol=0):
                raise ValueError("the fused output differs from the interleaved PyTorch activation")
            _FUSED_ACT_STATUS[key] = True
            logger.info("MAGI-2 using verified Triton expert SwiGLU on {} (width {})", *key)
        return out
    except torch.OutOfMemoryError:
        raise
    except Exception as exc:
        _FUSED_ACT_STATUS[key] = False
        logger.warning("MAGI-2 using PyTorch expert SwiGLU on {} (width {}): {}", *key, exc)
        return reference(x)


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
    fused_activation: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Apply one local head's interleaved gate/up and down projections in route order."""
    use_fused = fused_activation is not None and gathered.is_cuda and gathered.dtype == torch.bfloat16 and os.getenv("MAGI2_FUSED_ACT") == "1"
    batches, shifts, length = _plan(counts)
    positions = sorted_ids.new_tensor(shifts).index_select(0, sorted_ids)
    positions.add_(torch.arange(sorted_ids.numel(), device=sorted_ids.device))
    packed = gathered.new_zeros(length, gathered.shape[-1])
    packed.index_copy_(0, positions, gathered)
    for offset, height, group in batches:
        rows = packed.narrow(0, offset, height * len(group)).view(len(group), height, -1)
        gate_up = torch.bmm(rows, _weights(w13, group).transpose(1, 2))
        hidden = _checked_swiglu(gate_up, activation, fused_activation) if use_fused else activation(gate_up)
        del gate_up
        # Reuse the input buffer once the first GEMM finishes on this stream.
        torch.bmm(hidden, _weights(w2, group).transpose(1, 2), out=rows)
        del hidden
    return packed.index_select(0, positions)
