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

"""An FP32 tensor as three BF16 pieces that add up to it, for a GEMM of FP32 weights against BF16 activations on the
tensor cores: a product of two BF16s is exact in FP32, so the three pieces' products carry the FP32 weight's whole
product, and only their sums round.

Each piece is the top 16 bits of what the ones before it left, as ``split`` in ``inference/ops/musa/router_logits.mu``
cuts them: exact for every finite value from 2^-110 up; below, the last remainders are FP32 subnormals and what lies
under 2^-133 is lost.
"""

import torch
import triton
import triton.language as tl

TERMS = 3


@triton.jit
def _split_kernel(x_ptr, pieces_ptr, numel, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    ok = i < numel
    rest = tl.load(x_ptr + i, mask=ok, other=0.0)
    for t in tl.static_range(3):
        top = (rest.to(tl.int32, bitcast=True) & -0x10000).to(tl.float32, bitcast=True)
        tl.store(pieces_ptr + (2 - t) * numel + i, top.to(tl.bfloat16), mask=ok)
        rest -= top


def fp32_to_bf16x3(x: torch.Tensor) -> torch.Tensor:
    """FP32 ``x`` as (TERMS, *x.shape) BF16 that add up to it, smallest first: a GEMM that sums each apart and adds
    them in this order keeps the small ones' bits from the large one's rounding."""
    assert x.dtype == torch.float32 and not x.is_cpu
    x = x.contiguous()
    pieces = torch.empty(TERMS, *x.shape, dtype=torch.bfloat16, device=x.device)
    block = 1024
    _split_kernel[(triton.cdiv(x.numel(), block),)](x, pieces, x.numel(), BLOCK=block)
    return pieces
