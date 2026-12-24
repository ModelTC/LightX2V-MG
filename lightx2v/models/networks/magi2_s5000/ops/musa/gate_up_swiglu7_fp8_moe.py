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

"""Gate/Up FP8 GEMM, SwiGLU7 and the hidden's FP8 quantization in one MUSA kernel (``gate_up_swiglu7_fp8_moe.mu``),
so the routed hidden never round-trips through memory in BF16.

The kernel reads Gate/Up with 64-row gate and up tiles interleaved and writes the hidden channels in its vectorized
store order, so ``pack_`` reorders both expert weights in place once at load: Down's input channels follow the hidden.
"""

import functools
import hashlib
import os
from pathlib import Path

import numpy as np
import torch

# (d_head, d_expert): the 0912 400B experts, the 1117 MoE SR's and the 1117 base's.
SHAPES = frozenset({(256, 2560), (256, 1280), (512, 2048)})
_TILE_ROWS = 256
# Persistent CTAs of one launch, tuned on S5000.
_GRID = 56


def supported(d_head: int, d_expert: int) -> bool:
    return (d_head, d_expert) in SHAPES


@torch.no_grad()
def pack_(gate_up: torch.Tensor, down: torch.Tensor, d_head: int, d_expert: int) -> None:
    """In place, on MATE's Gate/Up (gate rows, then up rows of each expert) and Down (N, K) operands."""
    gate_up = gate_up.view(torch.uint8).view(-1, 2 * d_expert, d_head)
    down = down.view(torch.uint8).view(-1, d_head, d_expert)
    # 32 experts at a time bound the temporaries.
    for start in range(0, len(gate_up), 32):
        block = gate_up[start : start + 32]
        block.copy_(block.view(-1, 2, d_expert // 64, 64, d_head).transpose(1, 2).contiguous().view_as(block))
        block = down[start : start + 32]
        block.copy_(block.view(-1, d_head, d_expert // 32, 4, 8).transpose(-1, -2).contiguous().view_as(block))


def tiles(
    offsets: list[int], chunks: list[tuple[int, int]], device: torch.device, pinned: bool = False
) -> list[tuple[torch.Tensor, ...]]:
    """Per expert chunk: its expert row offsets, then the expert and first row of each 256-row tile, all relative to
    the chunk and uploaded in one copy (``pinned``: from page-locked memory without waiting on the stream)."""
    offsets = np.asarray(offsets, dtype=np.int64)
    parts, sizes = [], []
    for first, last in chunks:
        rel = offsets[first : last + 1] - offsets[first]
        counts = -(-np.diff(rel) // _TILE_ROWS)
        experts = np.repeat(np.arange(len(counts)), counts)
        rows = rel[experts] + (np.arange(len(experts)) - np.repeat(np.cumsum(counts) - counts, counts)) * _TILE_ROWS
        parts += [rel, experts, rows]
        sizes += [len(rel), len(experts), len(experts)]
    flat = torch.from_numpy(np.concatenate(parts).astype(np.int32))
    flat = flat.pin_memory().to(device, non_blocking=True) if pinned else flat.to(device)
    views = flat.split(sizes)
    return [tuple(views[i : i + 3]) for i in range(0, len(views), 3)]


@functools.cache
def _module(d_head: int, d_expert: int):
    from mate.jit import env
    from mate.jit.core import gen_jit_spec
    from mate.jit.gemm.deep_gemm.deep_gemm_utils import DEEP_GEMM_CUDA_FLAGS

    source = Path(__file__).with_name("gate_up_swiglu7_fp8_moe.mu")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    # MAGI2_GATE_UP_PIPELINE=0: one 256-wide K stage for every d_head (the kernel before the two-stage base path).
    one_stage = os.environ.get("MAGI2_GATE_UP_PIPELINE", "1") != "1"
    return gen_jit_spec(
        name=f"magi2_gate_up_swiglu7_fp8_moe_{d_head}_{d_expert}_{digest}{'_s1' if one_stage else ''}",
        sources=[source],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[
            *DEEP_GEMM_CUDA_FLAGS,
            "-DMARCH_TYPE=310",
            "-ffp-contract=off",
            f"-DMAGI2_D_HEAD={d_head}",
            f"-DMAGI2_D_EXPERT={d_expert}",
            *(["-DMAGI2_GU_ONE_STAGE"] if one_stage else []),
        ],
        extra_include_paths=[
            env.MATE_INCLUDE_DIR,
            env.MATE_CSRC_DIR,
            env.MUTLASS_INCLUDE_DIR,
            env.MUTLASS_INCLUDE_DIR.parent / "tools" / "util" / "include",
        ],
    ).build_and_load()


def run(
    a: torch.Tensor,
    gate_up: torch.Tensor,
    chunk_tiles: tuple[torch.Tensor, ...],
    out_g: torch.Tensor,
    out_u: torch.Tensor,
    mul_h: torch.Tensor,
    hidden: torch.Tensor,
) -> None:
    """``hidden`` (rows, d_expert) FP8 = SwiGLU7 of ``a`` (rows, d_head) FP8 through the chunk's packed experts."""
    _module(a.shape[1], hidden.shape[1]).get_function("run")(a, gate_up, *chunk_tiles, out_g, out_u, mul_h, hidden, _GRID)
