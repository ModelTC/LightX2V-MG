# Copyright (c) 2025 SandAI. All Rights Reserved.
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

from typing import List, Sequence, Tuple, Union

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol



def _is_word_aligned(tensor: torch.Tensor) -> bool:
    elements_per_word = 8 // tensor.element_size()
    return (
        tensor.stride(-1) == 1
        and tensor.shape[-1] % elements_per_word == 0
        and tensor.storage_offset() % elements_per_word == 0
        and all(stride % elements_per_word == 0 for stride in tensor.stride()[:-1])
    )


def copy_rows_(dst: torch.Tensor, src: torch.Tensor) -> torch.Tensor:
    """``dst.copy_(src)``, moving 8-byte words when both layouts allow it.

    The strided copy kernel pays one index computation per element, which caps 2-byte layout copies at about a
    third of HBM bandwidth.
    """
    # Dynamo cannot trace storage_offset(); under compile Inductor generates the copy kernel itself.
    if torch.compiler.is_compiling() or dst.dtype != src.dtype or src.element_size() >= 8:
        return dst.copy_(src)
    if _is_word_aligned(dst) and _is_word_aligned(src):
        dst.view(torch.int64).copy_(src.view(torch.int64))
        return dst
    return dst.copy_(src)


def _heads_to_rank_major(inputs: List[torch.Tensor], world_size: int) -> torch.Tensor:
    """[(seq, world_size * hn_i, hd)] -> (world_size * seq, sum(hn_i), hd); chunk r holds rank r's heads of every input.

    The all-to-all send layout; ``rank_major_to_heads`` undoes it on the way back.
    """
    seq, _, head_dim = inputs[0].shape
    heads = [input.shape[1] // world_size for input in inputs]
    packed = inputs[0].new_empty(world_size, seq, sum(heads), head_dim)
    head_offset = 0
    for input, input_heads in zip(inputs, heads):
        copy_rows_(
            packed[:, :, head_offset : head_offset + input_heads],
            input.unflatten(1, (world_size, input_heads)).transpose(0, 1),
        )
        head_offset += input_heads
    return packed.flatten(0, 1)


def rank_major_to_heads(tensor: torch.Tensor, world_size: int) -> torch.Tensor:
    """(world_size * seq, hn, hd) -> (seq, world_size * hn, hd): the inverse of ``_heads_to_rank_major``, applied to
    the output of ``scatter_seqlen_gather_head``."""
    seq = tensor.shape[0] // world_size
    merged = tensor.new_empty(seq, world_size, *tensor.shape[1:])
    copy_rows_(merged, tensor.unflatten(0, (world_size, seq)).transpose(0, 1))
    return merged.flatten(1, 2)


def scatter_seqlen_gather_head(
    tensor: torch.Tensor, split_sizes: List[int] = None, group: dist.ProcessGroup = None
) -> torch.Tensor:
    """
    Scatter seq_len and gather head_number, for example:
    input: (seq_len * cp, hn, hd)
    output: (seq_len, cp * hn, hd)
    NOTE: seq_len of output maybe not equal, which depends on split_sizes[rank]
    NOTE: rearrange the tensor after communication with ``rank_major_to_heads``: (cp, seq, hn, hd) -> (seq, cp * hn, hd)
    """
    if group is None or dist.get_world_size(group) == 1:
        return tensor
    group_world_size = dist.get_world_size(group)
    if split_sizes is None:
        assert (
            tensor.shape[0] % group_world_size == 0
        ), f"tensor.shape[0] {tensor.shape[0]} % group_world_size {group_world_size} != 0"
        split_sizes = [tensor.shape[0] // group_world_size] * group_world_size
    assert tensor.is_contiguous()
    assert tensor.dim() == 3, f"tensor must be 3D, but got {tensor.dim()}D"
    output = torch.empty(
        [group_world_size * split_sizes[dist.get_rank(group)], *tensor.shape[1:]], device=tensor.device, dtype=tensor.dtype
    )
    output_split_sizes = [split_sizes[dist.get_rank(group)]] * group_world_size
    dist.all_to_all_single(output, tensor, output_split_sizes, split_sizes, group=group)
    return output


def batch_scatter_head_gather_seqlen(
    inputs: List[torch.Tensor], split_sizes: List[int] = None, group: dist.ProcessGroup = None
) -> List[torch.Tensor]:
    """
    Batch scatter head_number and gather seq_len, for example:
    inputs[i] input: (seq_len_i, cp * hn_i, hd)
    outputs[i] output: (seq_len_i * cp, hn_i, hd)
    NOTE: seq_len of inputs maybe not equal across ranks, which depends on split_sizes[rank]
    NOTE: fuse along head dim before communication, and split back after
    """
    if group is None or dist.get_world_size(group) == 1:
        return inputs
    rank = dist.get_rank(group)
    group_world_size = dist.get_world_size(group)
    if split_sizes is None:
        split_sizes = [inputs[0].shape[0]] * group_world_size
    assert all(
        input.shape[0] == split_sizes[rank] for input in inputs
    ), f"inputs[0].shape[0] {inputs[0].shape[0]} != split_sizes[rank] {split_sizes[rank]}"
    assert all(input.dim() == 3 for input in inputs), f"inputs[0].dim() {inputs[0].dim()} != 3"
    inputs = _repeat_heads_to_world_size(inputs, group_world_size)

    head_split_number = [input.shape[1] // group_world_size for input in inputs]
    fused_input = _heads_to_rank_major(inputs, group_world_size)
    input_split_sizes = [inputs[0].shape[0]] * group_world_size

    fused_output = torch.empty([sum(split_sizes), *fused_input.shape[1:]], device=fused_input.device, dtype=fused_input.dtype)
    dist.all_to_all_single(fused_output, fused_input, split_sizes, input_split_sizes, group=group)
    outputs = torch.split(fused_output, head_split_number, dim=1)
    return outputs


def _repeat_heads_to_world_size(inputs: Sequence[torch.Tensor], world_size: int) -> List[torch.Tensor]:
    """GQA: repeat each kv tensor's heads up to ``world_size`` when it has fewer, so every rank gets one."""
    return [
        torch.repeat_interleave(t, repeats=world_size // t.shape[1], dim=1)
        if world_size % t.shape[1] == 0 and world_size != t.shape[1]
        else t
        for t in inputs
    ]


def _waited(tensor: torch.Tensor) -> torch.Tensor:
    """A functional collective's result once it has landed. Eager funcol returns an ``AsyncCollectiveTensor`` that
    waits only when an aten op reads it, and views of it stay unwaited; the MATE and Triton kernels the result goes to
    take its raw pointer instead."""
    return tensor.wait() if isinstance(tensor, funcol.AsyncCollectiveTensor) else tensor


def graph_scatter_head_gather_seqlen(
    inputs: Sequence[torch.Tensor], split_sizes: Sequence[Union[int, torch.SymInt]], group: dist.ProcessGroup
) -> Tuple[torch.Tensor, ...]:
    """:func:`batch_scatter_head_gather_seqlen` as one functional all-to-all:
    [(seq, world * hn_i, hd)] -> [(sum(split_sizes), hn_i, hd)]."""
    world_size = dist.get_world_size(group)
    if world_size == 1:
        # MCCL's all_to_all on a one-rank group returns an output it never filled; the identity needs none.
        return tuple(inputs)
    inputs = _repeat_heads_to_world_size(inputs, world_size)
    local_split_sizes = [inputs[0].shape[0]] * world_size
    gathered = funcol.all_to_all_single(_heads_to_rank_major(inputs, world_size), list(split_sizes), local_split_sizes, group)
    return torch.split(_waited(gathered), [t.shape[1] // world_size for t in inputs], dim=1)


def graph_scatter_seqlen_gather_head(
    tensor: torch.Tensor, split_sizes: Sequence[Union[int, torch.SymInt]], local_seq_len: int, group: dist.ProcessGroup
) -> torch.Tensor:
    """The inverse of :func:`graph_scatter_head_gather_seqlen`: (sum(split_sizes), hn, hd) -> (local_seq_len, world *
    hn, hd)."""
    world_size = dist.get_world_size(group)
    if world_size == 1:
        return tensor
    scattered = funcol.all_to_all_single(tensor.contiguous(), [local_seq_len] * world_size, list(split_sizes), group)
    return rank_major_to_heads(_waited(scattered), world_size)
