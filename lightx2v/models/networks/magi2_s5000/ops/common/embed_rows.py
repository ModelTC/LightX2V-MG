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

"""A narrow linear layer over some rows of a sequence, written straight into those rows of its output: magi2's video
and audio embedders (48 or 64 channels into 4 * 3072), whose fp32 output never exists whole."""

import torch


# The fp32 embedding the reference holds at a time: 10922 rows of 4 * 3072, 5461 of 4 * 6144. On one S5000 this
# costs 1-3% over embedding every row at once, which holds 13 GiB of a 30 s SR rank's rows.
_CHUNK_BYTES = 512 << 20


def _chunk_rows(n: int) -> int:
    """Rows whose fp32 embedding into *n* columns fills :data:`_CHUNK_BYTES`; a wider adapter takes fewer rows
    rather than more memory."""
    return max(1, _CHUNK_BYTES // (n * 4))


def embed_rows_ref_(out, x, rows, weight, bias, extra=None, extra_mask=None) -> None:
    """``embed_rows_`` in torch, a chunk of rows at a time."""
    step = _chunk_rows(weight.shape[0])
    for start in range(0, rows.numel(), step):
        chunk = rows[start : start + step]
        y = torch.nn.functional.linear(x[:, : weight.shape[1]].index_select(0, chunk).float(), weight.float(), bias.float())
        if extra is not None:
            y = torch.where(extra_mask.index_select(0, chunk)[:, None], y + extra.float(), y)
        out.index_copy_(0, chunk, y.to(out.dtype))
