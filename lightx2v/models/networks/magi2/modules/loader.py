# SPDX-License-Identifier: Apache-2.0
"""Safetensors checkpoint inspection, EP row-slicing, and weight loading for MAGI-2 DiTs."""

from __future__ import annotations

import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import torch
from loguru import logger
from safetensors import safe_open
from torch import nn

from lightx2v.common.offload.module_adapter import assign_module_tensor
from lightx2v.models.networks.magi2.checkpoint_io import (
    _PREVIEW_EP_SHARD_SUFFIXES,
    Magi2ExpertShard,
    _read_rows,
    _relayout_preview_experts,
    map_preview_key,
    map_refiner_key,
    read_weight_map,
    unit_key,
    unit_sort_key,
)
from lightx2v.utils.utils import is_main_process


def _named_tensors(model: nn.Module):
    yield from model.named_parameters()
    yield from model.named_buffers()


def _rms_norm_param_names(model: nn.Module) -> set[str]:
    from lightx2v.models.networks.magi2.modules.layers import Magi2ModalityRMSNorm

    return {f"{module_name}.weight" for module_name, module in model.named_modules() if isinstance(module, Magi2ModalityRMSNorm)}


def _fp32_param_names(model: nn.Module) -> set[str]:
    names: set[str] = set()
    for name, _ in _named_tensors(model):
        if name.startswith(("pre_adapter.", "post_adapter.")) or ".mhc_" in name or name.endswith((".router.gate", ".router.expert_bias", ".sinks")):
            names.add(name)
    return names | _rms_norm_param_names(model)


def assert_magi2_fp32_params(model: nn.Module) -> None:
    tensors = dict(_named_tensors(model))
    wrong = {name: tensors[name].dtype for name in sorted(_fp32_param_names(model)) if tensors[name].dtype != torch.float32}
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
    weight_map = read_weight_map(checkpoint_dir)
    key_fn = map_preview_key if is_preview else map_refiner_key

    units: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    dropped = 0
    for source_name, path in weight_map.items():
        target = key_fn(source_name)
        if not target:
            dropped += 1
            continue
        units[unit_key(target)][path].append((source_name, target))
    if dropped:
        logger.info(f"[magi2] skipped {dropped} raw non-EMA tensor(s) while reading {checkpoint_dir}")

    fp32_names = _fp32_param_names(model)
    rms_norm_names = _rms_norm_param_names(model)
    loaded: set[str] = set()
    unit_names = sorted(units, key=unit_sort_key)
    total_units = len(unit_names)
    is_rank0 = is_main_process()
    t_load_start = time.perf_counter()

    def read_shard(item: tuple[str, list[tuple[str, str]]]) -> dict[str, torch.Tensor]:
        path, entries = item
        out: dict[str, torch.Tensor] = {}
        with safe_open(path, framework="pt") as handle:
            for source_name, target_name in entries:
                row_range = shard.row_range if target_name.endswith(_PREVIEW_EP_SHARD_SUFFIXES) else None
                out[target_name] = _read_rows(handle, source_name, row_range=row_range)
        return out

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for unit_idx, unit_name in enumerate(unit_names, start=1):
            unit_by_shard = units[unit_name]
            if resident_block_indices is not None:
                if unit_name.startswith("blocks."):
                    block_idx = int(unit_name.split(".", 1)[1])
                    is_res = block_idx in resident_block_indices
                else:
                    is_res = bool(adapters_on_device)
                unit_device = device if is_res else torch.device("cpu")
                unit_pin = pin_cpu and not is_res
            else:
                unit_device = device
                unit_pin = pin_cpu and (device.type == "cpu")

            unit_raw: dict[str, torch.Tensor] = {}
            if len(unit_by_shard) == 1:
                unit_raw.update(read_shard(next(iter(unit_by_shard.items()))))
            else:
                for shard_state in pool.map(read_shard, unit_by_shard.items()):
                    unit_raw.update(shard_state)

            unit_state = _relayout_preview_experts(unit_raw) if is_preview else unit_raw
            del unit_raw

            for name in list(unit_state.keys()):
                tensor = unit_state.pop(name)
                dtype = torch.float32 if name in fp32_names else param_dtype
                tensor = tensor.to(device=unit_device, dtype=dtype)
                if name in rms_norm_names:
                    tensor = tensor + 1.0
                if unit_pin and tensor.device.type == "cpu":
                    tensor = tensor.pin_memory()
                assign_module_tensor(model, name, tensor)
                loaded.add(name)
            del unit_state
            if is_rank0 and (unit_idx % 10 == 0 or unit_idx == total_units):
                logger.info(f"[magi2] loaded {unit_idx}/{total_units} units ({unit_name}) from {checkpoint_dir} in {time.perf_counter() - t_load_start:.1f}s")

    _assert_full_coverage(model, loaded)
    assert_magi2_fp32_params(model)
    for param in model.parameters():
        param.requires_grad = False
    return model.eval()


def load_magi2_weights(model, checkpoint_dir, shard, device, *, offload_blocks, pin_memory, block_range=None, weight_group=None):
    """Read the distributed MAGI-2 weights in their native order and precision."""
    from .layers import GroupedLinear

    targets = model.state_dict()
    by_file = defaultdict(list)
    for source, path in read_weight_map(checkpoint_dir).items():
        name = map_refiner_key(source)
        if block_range is not None:
            if name.startswith("blocks."):
                _, index, key = name.split(".", 2)
                if int(index) not in block_range:
                    continue
                name = f"blocks.{int(index) - block_range.start}.{key}"
            elif name.startswith(("pre_adapter.", "post_adapter.")) and name not in targets:
                continue
        by_file[path].append((source, name))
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
                    module.weight_group = weight_group
                    count = target.size(0) // shard.ep_size
                    rows = (shard.ep_rank * count, (shard.ep_rank + 1) * count)
                    target = target[:count]
                tensor = _read_rows(handle, source, row_range=rows)
                if tensor.shape != target.shape or tensor.dtype != target.dtype:
                    raise ValueError(f"{source}: checkpoint {tensor.shape} {tensor.dtype}, expected {target.shape} {target.dtype}")
                if not offload_blocks or not name.startswith("blocks."):
                    tensor = tensor.to(device)
                if pin_memory and tensor.device.type == "cpu":
                    tensor = tensor.pin_memory()
                assign_module_tensor(model, name, tensor)
                loaded.add(name)
    _assert_full_coverage(model, loaded)
