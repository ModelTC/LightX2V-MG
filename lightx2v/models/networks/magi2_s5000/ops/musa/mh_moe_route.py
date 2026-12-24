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

"""Multi-head MoE routing in one pass over the router's logits (``mh_moe_route.mu``), where torch takes six and
holds two more copies of them: the MAGI-2 MoE SR routes 64 MB of logits a chunk, 0.33 ms on an S5000 against 0.47.
"""

import functools
import hashlib
import importlib.util
from pathlib import Path
from typing import Optional

import torch

from ..common.mh_moe_route import torch_mh_moe_topk

# The top-k lists the kernel is written for, and the experts a thread reads at once; see ``kPerLoad``.
_TOP_K = (6, 8)
_PER_LOAD = 4


@functools.cache
def _module():
    from mate.jit import env
    from mate.jit.core import gen_jit_spec

    source = Path(__file__).with_name("mh_moe_route.mu")
    return gen_jit_spec(
        name=f"magi2_mh_moe_route_{hashlib.sha256(source.read_bytes()).hexdigest()[:12]}",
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


def _takes(router_logits: torch.Tensor, top_k: int, score_func: str, expert_bias: Optional[torch.Tensor]) -> bool:
    """Whether the kernel takes this call; anything else is the torch reference's."""
    return (
        importlib.util.find_spec("mate") is not None
        and score_func == "sigmoid"
        and top_k in _TOP_K
        and router_logits.device.type == "musa"
        and router_logits.dtype == torch.float32
        and router_logits.is_contiguous()
        and router_logits.ndim == 3
        and router_logits.shape[-1] % _PER_LOAD == 0
        and router_logits.shape[-1] >= top_k
        # The kernel has no backward; routing that a loss reaches stays with the reference's autograd.
        and not (torch.is_grad_enabled() and router_logits.requires_grad)
        and (expert_bias is None or (expert_bias.dtype == torch.float32 and expert_bias.is_contiguous()))
    )


def musa_mh_moe_topk(
    router_logits: torch.Tensor, top_k: int, *, score_func: str, expert_bias: Optional[torch.Tensor], route_norm: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """``mh_moe_topk``'s MUSA kernel. See :func:`torch_mh_moe_topk`; the arguments are the same.

    The kernel's own sigmoid is a rounding away from torch's, so a row whose k-th and (k+1)-th biased scores are that
    close may take either; the probs it reports are the scores of the experts it picked, normalized over them.
    """
    if not _takes(router_logits, top_k, score_func, expert_bias):
        return torch_mh_moe_topk(router_logits, top_k, score_func=score_func, expert_bias=expert_bias, route_norm=route_norm)
    heads, tokens, _ = router_logits.shape
    probs = torch.empty(heads, tokens, top_k, dtype=torch.float32, device=router_logits.device)
    indices = torch.empty(heads, tokens, top_k, dtype=torch.int64, device=router_logits.device)
    _module().get_function("run")(router_logits, expert_bias, probs, indices, route_norm)
    return probs, indices
