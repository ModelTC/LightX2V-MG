# SPDX-License-Identifier: Apache-2.0
"""Safetensors checkpoint inspection, EP row-slicing, and weight loading for MAGI-2 DiTs."""

from __future__ import annotations

from collections import defaultdict

import torch
from safetensors import safe_open
from torch import nn

from lightx2v.common.offload.module_adapter import assign_module_tensor
from lightx2v.models.networks.magi2.checkpoint_io import Magi2ExpertShard, _read_rows, is_preview_fp32_key, map_refiner_key, read_weight_map, stream_magi2_units


def _named_tensors(model: nn.Module):
    yield from model.named_parameters()
    yield from model.named_buffers()


def assert_magi2_fp32_params(model: nn.Module) -> None:
    wrong = {name: tensor.dtype for name, tensor in _named_tensors(model) if is_preview_fp32_key(name) and tensor.dtype != torch.float32}
    if wrong:
        raise ValueError(f"{type(model).__name__}: expected FP32 for sensitive tensors, got {wrong}")


def _assert_full_coverage(model: nn.Module, loaded: set[str]) -> None:
    required = {name for name, _ in _named_tensors(model)}
    missing = sorted(required - loaded)
    if missing:
        raise ValueError(f"{type(model).__name__}: {len(missing)} checkpoint tensor(s) missing, first: {missing[:8]}")
    unexpected = sorted(loaded - required)
    if unexpected:
        raise ValueError(f"{type(model).__name__}: {len(unexpected)} unexpected tensor(s), first: {unexpected[:8]}")


def load_dit_weights_from_dir(
    model: nn.Module,
    *,
    checkpoint_dir: str,
    is_preview: bool,
    shard: Magi2ExpertShard,
    param_dtype: torch.dtype,
    device: torch.device,
    pin_cpu: bool = False,
    max_workers: int = 8,
    resident_block_indices: frozenset[int] | None = None,
    adapters_on_device: bool | None = None,
) -> nn.Module:
    """Load MAGI-2 Preview or Refiner weights lazily per-unit with EP sharding and exact dtype/norm rules."""
    loaded = set()
    for _, weights in stream_magi2_units(
        checkpoint_dir=checkpoint_dir,
        mode="preview" if is_preview else "refiner",
        arch_config=model.arch_config,
        shard=shard,
        param_dtype=param_dtype,
        device=device,
        resident_block_indices=resident_block_indices,
        adapters_on_device=adapters_on_device,
        pin_cpu=pin_cpu,
        max_workers=max_workers,
    ):
        for name, tensor in weights.items():
            if pin_cpu and tensor.device.type == "cpu":
                tensor = tensor.pin_memory()
            assign_module_tensor(model, name, tensor)
            loaded.add(name)

    _assert_full_coverage(model, loaded)
    assert_magi2_fp32_params(model)
    for param in model.parameters():
        param.requires_grad = False
    return model.eval()


def load_magi2_weights(model, checkpoint_dir, shard, device, *, offload_blocks, pin_memory, resident_block_indices=frozenset(), weight_group=None, preallocate_experts=False, pack_experts=False):
    """Read the distributed MAGI-2 weights in their native order and precision."""
    from .kernels import register_process_group
    from .layers import GroupedLinear

    targets = model.state_dict()
    pinned_experts = {}
    packed = {}
    if pack_experts:
        from lightx2v_platform.ops.offload import get_expert_unpacker

        from .packed_expert import PackedExpert

        if not offload_blocks or not pin_memory or get_expert_unpacker(torch.device(device)) is None:
            raise ValueError("magi2_pack_experts requires pinned block offload and a backend with unpack_expert")

    if (preallocate_experts or pack_experts) and offload_blocks and pin_memory:
        # Reserve the rank-local expert shards before checkpoint reads fill the local NUMA node.
        for name, target in targets.items():
            if name.endswith((".W_gate_up", ".W_down")) and int(name.split(".", 2)[1]) not in resident_block_indices:
                if pack_experts:
                    _, index, key = name.split(".", 2)
                    packed.setdefault(int(index), {})[key] = PackedExpert(target.shape)
                else:
                    pinned_experts[name] = torch.empty_like(target, device="cpu", pin_memory=True)

    by_file = defaultdict(list)
    for source, path in read_weight_map(checkpoint_dir).items():
        by_file[path].append((source, map_refiner_key(source)))
    loaded = set()
    for path, entries in sorted(by_file.items()):
        with safe_open(path, framework="pt") as handle:
            for source, name in entries:
                target = targets[name]
                # Both the router and its experts are sliced by the same head interval.
                rows = shard.row_range if ".moe_mlp." in name else None
                if weight_group is not None and rows is None and target.dtype == torch.bfloat16 and target.ndim == 2:
                    # Only the routed experts are already sharded. Gather the other linears on demand within one SP group.
                    module = model.get_submodule(name.removesuffix(".weight"))
                    if not isinstance(module, GroupedLinear) or target.size(0) % shard.ep_size:
                        raise ValueError(f"Cannot shard {source} across {shard.ep_size} ranks")
                    module.weight_group_key = register_process_group(weight_group)
                    count = target.size(0) // shard.ep_size
                    rows = (shard.ep_rank * count, (shard.ep_rank + 1) * count)
                    target = target[:count]
                tensor = _read_rows(handle, source, row_range=rows)
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(f"{source}: checkpoint {tensor.shape} {tensor.dtype}, expected {target.shape} {target.dtype}")
                if not offload_blocks or not name.startswith("blocks.") or int(name.split(".", 2)[1]) in resident_block_indices:
                    tensor = tensor.to(device)
                elif pack_experts and name.endswith((".W_gate_up", ".W_down")):
                    # Keep the meta parameter as the slot schema. Only encoded CPU data is retained.
                    _, index, key = name.split(".", 2)
                    packed[int(index)][key].encode(tensor)
                    loaded.add(name)
                    continue
                if name in pinned_experts:
                    tensor = pinned_experts.pop(name).copy_(tensor)
                elif pin_memory and tensor.device.type == "cpu":
                    tensor = tensor.pin_memory()
                assign_module_tensor(model, name, tensor)
                loaded.add(name)
    _assert_full_coverage(model, loaded)
    return packed
