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

"""The router's GEMM on the tensor cores (``router_logits.mu``).

The FP32 gate goes to the kernel as three BF16 pieces that sum to it to the bit, which is what lets the GEMM run
there: 154 TFLOP/s against the 23 this card's FP32 holds, so the logits of a 10 s MoE SR rank take 3.0 ms where
the FP32 einsum and the FP32 copy of the tokens it reads take 12.2.
"""

import functools
import hashlib
import importlib.util
from pathlib import Path

import torch


# The experts, the channels of a GEMM step and the BF16 pieces of a gate weight the kernel is built for; see
# ``kExperts``, ``BK`` and ``kTerms``.
_EXPERTS, _BLOCK_K, _TERMS = 256, 64, 3


def router_logits_ref(x_heads: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """The router's logits as the FP32 einsum of a FP32 copy of the tokens: (S, H, D) x (H, E, D) -> (H, S, E)."""
    return torch.einsum("shd,hed->hse", x_heads.float(), gate)


@functools.cache
def _module():
    from mate.jit import env
    from mate.jit.core import gen_jit_spec
    from mate.jit.gemm.deep_gemm.deep_gemm_utils import DEEP_GEMM_CUDA_FLAGS

    source = Path(__file__).with_name("router_logits.mu")
    return gen_jit_spec(
        name=f"magi2_router_logits_{hashlib.sha256(source.read_bytes()).hexdigest()[:12]}",
        sources=[source],
        extra_cflags=["-O3"],
        extra_cuda_cflags=[*DEEP_GEMM_CUDA_FLAGS, "-DMARCH_TYPE=310", "-ffp-contract=off"],
        extra_include_paths=[
            env.MATE_INCLUDE_DIR,
            env.MATE_CSRC_DIR,
            env.MUTLASS_INCLUDE_DIR,
            env.MUTLASS_INCLUDE_DIR.parent / "tools" / "util" / "include",
        ],
    ).build_and_load()


def _gate_bf16x3(gate: torch.Tensor) -> torch.Tensor:
    """``(heads, experts, d)`` FP32 gate as ``(heads, experts, _TERMS * d)`` BF16 pieces whose sum is it, smallest
    first; see ``split`` in ``router_logits.mu``. The kernel accumulates them in the order they lie, so the small
    ones go in before the large ones take the accumulator's low bits.

    Exact for every finite weight from 2^-110 up; below, the last remainders are FP32 subnormals and what lies
    under 2^-133 is lost. Cut each call, in a few microseconds: under SimpleFSDP the gate is a new all-gathered
    tensor every time, so there is nothing to keep them by.
    """
    heads, experts, d = gate.shape
    pieces = torch.empty(heads, experts, _TERMS * d, dtype=torch.bfloat16, device=gate.device)
    _module().get_function("split")(gate, pieces)
    return pieces


def _takes(x_heads: torch.Tensor, gate: torch.Tensor) -> bool:
    """Whether the kernel takes this call; anything else is the reference's."""
    return (
        importlib.util.find_spec("mate") is not None
        and x_heads.device.type == "musa"
        and x_heads.dtype == torch.bfloat16
        and x_heads.ndim == 3
        and x_heads.is_contiguous()
        and x_heads.shape[2] % _BLOCK_K == 0
        and gate.dtype == torch.float32
        and gate.is_contiguous()
        and tuple(gate.shape) == (x_heads.shape[1], _EXPERTS, x_heads.shape[2])
        # The kernel has no backward; a router a loss reaches stays with the reference's autograd.
        and not (torch.is_grad_enabled() and (x_heads.requires_grad or gate.requires_grad))
    )


def musa_mh_moe_router_logits(x_heads: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``mh_moe_router_logits``'s MUSA kernel. See :func:`router_logits_ref`; the arguments are the same.

    Every product of two BF16s is exact in FP32 and the small pieces go in first, so a logit is no further from the
    FP64 product than the FP32 GEMM's (1.9e-7 rms against 2.9e-7 at D=256, 3.8e-7 against 4.1e-7 at D=512, on
    logits of about 0.8). It is not the same bits, though: a row whose k-th and (k+1)-th biased scores are within
    the two GEMMs' rounding may route elsewhere.
    """
    if not _takes(x_heads, gate):
        return router_logits_ref(x_heads, gate)
    tokens, heads, _ = x_heads.shape
    logits = torch.empty(heads, tokens, _EXPERTS, dtype=torch.float32, device=x_heads.device)
    _module().get_function("run")(x_heads, _gate_bf16x3(gate), logits)
    return logits
