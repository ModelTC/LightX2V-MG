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

"""The attention output's way back to token order: modality permutation, gate and BF16 cast in one pass."""

from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["rows"])
def _permute_gate_kernel(
    x_ptr,
    perm_ptr,
    g_ptr,
    out_ptr,
    rows,
    stride_r,
    stride_x,
    stride_g,
    H: tl.constexpr,
    HN: tl.constexpr,
    D: tl.constexpr,
    GATE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = row < rows
    token, head = row // H, row % H
    d = tl.arange(0, D)[None, :]
    src = tl.load(perm_ptr + token, mask=mask, other=0)
    offset = (head // HN) * stride_r + src * stride_x + (head % HN) * D
    x = tl.load(x_ptr + offset[:, None] + d, mask=mask[:, None], other=0.0).to(tl.float32)
    if GATE:
        x = x * tl.load(g_ptr + token * stride_g + head, mask=mask, other=0.0).to(tl.float32)[:, None]
    tl.store(out_ptr + row[:, None] * D + d, x.to(tl.bfloat16), mask=mask[:, None])


def _permute_gate_meta(x, perm, gate):
    return x.new_empty(perm.shape[0], x.shape[0] * x.shape[2] * x.shape[3], dtype=torch.bfloat16)


def permute_gate(x: torch.Tensor, perm: torch.Tensor, gate: Optional[torch.Tensor]) -> torch.Tensor:
    """``(heads[perm] * gate[..., None]).flatten(1).bfloat16()``; no gate if None.

    The caller applies the sigmoid: no Triton formulation rounds like MUSA's ``torch.sigmoid``. ``x`` (r, t, hn, d) is rank-major, as a Ulysses all-to-all returns it: ``heads`` (t, r * hn, d) takes chunk i's
    heads as heads [i * hn, (i + 1) * hn). Heads already in order are ``heads.unsqueeze(0)``.
    """
    ranks, _, heads, head_dim = x.shape
    assert x.stride(2) == head_dim and x.stride(3) == 1 and (gate is None or gate.stride(1) == 1)
    out = _permute_gate_meta(x, perm, gate)
    rows = perm.shape[0] * ranks * heads
    # MUSA's Triton runs the [block, head_dim] tile 3x faster at 32 rows a warp.
    block = 128 if x.device.type == "musa" else 32
    if rows:
        _permute_gate_kernel[(triton.cdiv(rows, block),)](
            x,
            perm,
            x if gate is None else gate,
            out,
            rows,
            x.stride(0),
            x.stride(1),
            0 if gate is None else gate.stride(0),
            H=ranks * heads,
            HN=heads,
            D=head_dim,
            GATE=gate is not None,
            BLOCK=block,
            num_warps=4,
        )
    return out
