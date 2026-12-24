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

"""A narrow linear layer over some rows of a sequence, written straight into those rows of its output
(``embed_rows.mu``): magi2's video and audio embedders.

MUSA's Triton compiles the portable kernel into something ~100x slower than torch's GEMMs, and those in turn hold an
fp32 embedding 2.7x the size of the rows they round to - in chunks, so that it fits. This one holds a tile of it in
registers and writes the rounded rows only.
"""

import functools
import hashlib
import importlib.util
from pathlib import Path
from typing import Optional

import torch

from ..common.embed_rows import embed_rows_ref_

# A thread's columns of a row, which it stores as one 8 or 16 byte value; see ``kColsPerThread``.
_COLS_PER_THREAD = 4


@functools.cache
def _module():
    from mate.jit import env
    from mate.jit.core import gen_jit_spec

    source = Path(__file__).with_name("embed_rows.mu")
    return gen_jit_spec(
        name=f"magi2_embed_rows_{hashlib.sha256(source.read_bytes()).hexdigest()[:12]}",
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


def _takes(out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> bool:
    """Whether the kernel takes this call. The embedders are fp32 layers over an fp32 input, and their output's rows
    are a whole number of a thread's stores wide; anything else is the reference's."""
    return (
        importlib.util.find_spec("mate") is not None
        and out.dtype in (torch.bfloat16, torch.float32)
        and x.dtype == weight.dtype == bias.dtype == torch.float32
        and out.stride(1) == 1
        and x.stride(1) == 1
        and out.shape[1] % _COLS_PER_THREAD == 0
        and out.stride(0) % _COLS_PER_THREAD == 0
    )

@torch.no_grad()
def embed_rows_(
    out: torch.Tensor,
    x: torch.Tensor,
    rows: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    extra: Optional[torch.Tensor] = None,
    extra_mask: Optional[torch.Tensor] = None,
) -> None:
    """``out[rows] = x[rows, :K] @ weight.T + bias``, plus ``extra`` (N,) on the rows the bool ``extra_mask`` over
    ``x`` marks, in fp32 and rounded once to ``out``'s dtype, for ``weight`` (N, K). Shapes the kernel does not
    take run the torch reference."""
    if not _takes(out, x, weight, bias):
        return embed_rows_ref_(out, x, rows, weight, bias, extra, extra_mask)
    if not rows.numel():
        return
    # The weight is read as [K, N] so that a block's columns of a channel are next to each other. The transpose is
    # 2 MB at most, against the 5 GB of rows the kernel goes on to write.
    _module().get_function("run")(
        out,
        out.stride(0),
        x,
        x.stride(0),
        rows.to(torch.int64).contiguous(),
        weight.t().contiguous(),
        bias.contiguous(),
        extra if extra is None else extra.contiguous(),
        extra_mask if extra_mask is None else extra_mask.contiguous().view(torch.uint8),
    )
