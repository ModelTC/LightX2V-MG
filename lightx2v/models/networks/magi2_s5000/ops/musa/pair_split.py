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

"""Neighbouring key lists split into what they share and what they do not (``pair_split.mu``)."""

import functools
import hashlib
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F



@functools.cache
def _module():
    from mate.jit import env
    from mate.jit.core import gen_jit_spec

    source = Path(__file__).with_name("pair_split.mu")
    return gen_jit_spec(
        name=f"magi2_pair_split_{hashlib.sha256(source.read_bytes()).hexdigest()[:12]}",
        sources=[source],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-Od3", "-O2", "-DNDEBUG", "-fno-strict-aliasing"],
        extra_include_paths=[
            env.MATE_INCLUDE_DIR,
            env.MATE_CSRC_DIR,
            env.MUTLASS_INCLUDE_DIR,
            env.MUTLASS_INCLUDE_DIR.parent / "tools" / "util" / "include",
        ],
    ).build_and_load()

@torch.no_grad()
def hash_pair_split(lists: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``inference.ops.attention.pair_split``: a CTA a pair, hashing one list into shared memory and looking the
    other's keys up in it, so the cost goes with K rather than the sequence length; K is at most 16384.
    Atomics hand out the output slots, so a segment's order, and with it the attention's summation order, changes
    from run to run: deterministic mode takes ``torch_pair_split``."""
    tiles, groups, k = lists.shape
    pairs = tiles // 2
    shared = torch.empty(pairs, groups, k, dtype=torch.int32, device=lists.device)
    priv = torch.empty(pairs, groups, 2, k, dtype=torch.int32, device=lists.device)
    shared_len = torch.empty(pairs, groups, dtype=torch.int32, device=lists.device)
    priv_len = torch.empty(pairs, groups, 2, dtype=torch.int32, device=lists.device)
    _module().get_function("run")(lists[: 2 * pairs].contiguous(), shared, priv, shared_len, priv_len)
    return shared, priv, shared_len, priv_len

@torch.no_grad()
def torch_pair_split(lists: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """The same split by a sort of each pair's two lists together, for devices without the kernel; each segment
    keeps its list's order, so the result is the same from run to run."""
    tiles, groups, k = lists.shape
    pairs = tiles // 2
    pair_lists = lists[: 2 * pairs].view(pairs, 2, groups, k).transpose(1, 2)  # [pairs, G, 2, K]
    keys, slots = pair_lists.reshape(pairs, groups, 2 * k).sort(-1)
    # Neither list repeats a key, so a key both want is one the sorted pair holds twice, side by side.
    twice = keys[..., 1:] == keys[..., :-1]
    in_both = F.pad(twice, (1, 0)) | F.pad(twice, (0, 1))
    is_shared = torch.empty_like(in_both).scatter_(-1, slots, in_both).view(pairs, groups, 2, k)

    # A list's own order is immaterial, so sorting the flags gathers each segment into the front of a row.
    order = (~is_shared).to(torch.int8).argsort(dim=-1, stable=True)
    sorted_lists = pair_lists.gather(-1, order)
    shared_len = is_shared.sum(-1, dtype=torch.int32)
    # Reversed, a row's private tail becomes its head, which is where the attention reads a segment from.
    return (
        sorted_lists[:, :, 0].contiguous(),
        sorted_lists.flip(-1).contiguous(),
        shared_len[:, :, 0].contiguous(),
        (k - shared_len).to(torch.int32).contiguous(),
    )
