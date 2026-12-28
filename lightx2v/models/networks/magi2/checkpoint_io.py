# SPDX-License-Identifier: Apache-2.0
"""Safetensors inspection, arch resolution, and per-unit EP streaming loader for MAGI-2."""

from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from collections.abc import Callable, MutableMapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from typing import Any, Iterator

import torch
import torch.distributed as dist
from loguru import logger
from safetensors import safe_open

from lightx2v.common.offload.resident import uniform_resident_indices
from lightx2v.common.offload.shared_weight_map import SharedWeightViewMap
from lightx2v.models.networks.magi2.arch_config import (
    Magi2ArchConfig,
    Magi2PreviewArchConfig,
    Magi2RefinerArchConfig,
)
from lightx2v.utils.parallel import is_main_process

_INDEX_NAME = "model.safetensors.index.json"
_SINGLE_NAME = "model.safetensors"

_LAYER_KEY_RE = re.compile(r"^block\.layers\.(\d+)\.(.+)$")

# Preview key regexes
_CKPT_W_GATE = "W_gate"
_CKPT_W_UP = "W_up"
_CKPT_W_DOWN = "W_down"
_RAW_EXPERT_BIAS_RE = re.compile(r"^block\.layers\.(\d+)\.mlp\.moe_mlp\.router\.expert_bias$")
_EMA_EXPERT_BIAS_RE = re.compile(r"^block\.layers\.(\d+)\.mlp\.moe_mlp\.router\.expert_bias_ema$")
_MHC_PHI_RE = re.compile(r"^(.*)\.mhc_phi_fused_(attn|mlp)$")
_MHC_PARAM_RE = re.compile(r"^(.*)\.mhc_(alpha|bias)_(pre|post|res)_(attn|mlp)$")
_SINKS_RE = re.compile(r"^(.*)\.attention\.sinks$")
_MOE_GATE_RE = re.compile(r"^(.*)\.moe_mlp\.gate$")

_PREVIEW_EP_SHARD_SUFFIXES = (
    "moe_mlp.router.gate",
    "moe_mlp.router.expert_bias",
    f"moe_mlp.{_CKPT_W_GATE}",
    f"moe_mlp.{_CKPT_W_UP}",
    f"moe_mlp.{_CKPT_W_DOWN}",
)

_OFFICIAL_EP_SHARD_SUFFIXES = (
    "moe_mlp.router.gate",
    "moe_mlp.router.expert_bias",
    "moe_mlp.experts.w13_weight",
    "moe_mlp.experts.w2",
)


@dataclass(frozen=True)
class Magi2ExpertShard:
    """Head-major 1D EP slice specification for MAGI-2 MoE layers."""

    ep_size: int
    ep_rank: int
    num_heads: int
    num_experts: int

    @property
    def local_num_heads(self) -> int:
        return self.num_heads // self.ep_size

    @classmethod
    def from_group(
        cls,
        *,
        ep_group: dist.ProcessGroup | None,
        num_heads: int,
        num_experts: int,
    ) -> Magi2ExpertShard:
        ep_size = 1 if ep_group is None else dist.get_world_size(ep_group)
        ep_rank = 0 if ep_group is None else dist.get_rank(ep_group)
        if num_heads % ep_size != 0:
            raise ValueError(f"MAGI-2 expert parallelism requires ep_size ({ep_size}) to divide moe_num_heads ({num_heads})")
        return cls(ep_size=ep_size, ep_rank=ep_rank, num_heads=num_heads, num_experts=num_experts)

    @property
    def row_range(self) -> tuple[int, int] | None:
        if self.ep_size == 1:
            return None
        rows = self.local_num_heads * self.num_experts
        return self.ep_rank * rows, (self.ep_rank + 1) * rows


class _UnpinnedCPUWeightMap(SharedWeightViewMap, MutableMapping):
    """Pass file-backed or already pinned CPU tensors to WeightModule.load() without copying."""

    def __init__(self, data: dict[str, torch.Tensor]) -> None:
        self._data = data

    def is_shared(self, key: str) -> bool:
        return key in self._data and self._data[key].device.type == "cpu"

    def take(self, key: str) -> torch.Tensor:
        # consume_weight checks is_shared after take. Keep the view until this unit is loaded.
        return self._data[key]

    def __getitem__(self, key: str) -> torch.Tensor:
        return self._data[key]

    def __setitem__(self, key: str, value: torch.Tensor) -> None:
        self._data[key] = value

    def __delitem__(self, key: str) -> None:
        del self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __contains__(self, key: object) -> bool:
        return key in self._data


# ---------------------------------------------------------------------------
# Safetensors header utilities
# ---------------------------------------------------------------------------


def read_weight_map(checkpoint_dir: str) -> dict[str, str]:
    index_path = os.path.join(checkpoint_dir, _INDEX_NAME)
    if os.path.exists(index_path):
        with open(index_path, encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        return {name: os.path.join(checkpoint_dir, shard) for name, shard in weight_map.items()}

    single_path = os.path.join(checkpoint_dir, _SINGLE_NAME)
    if not os.path.exists(single_path):
        raise FileNotFoundError(f"No {_INDEX_NAME} or {_SINGLE_NAME} found under {checkpoint_dir}")
    with safe_open(single_path, framework="pt") as handle:
        return {name: single_path for name in handle.keys()}


def checkpoint_shapes(checkpoint_dir: str) -> dict[str, tuple[int, ...]]:
    """Read tensor shapes from safetensors headers without loading tensor payloads."""
    by_file: dict[str, list[str]] = defaultdict(list)
    for name, path in read_weight_map(checkpoint_dir).items():
        by_file[path].append(name)
    shapes: dict[str, tuple[int, ...]] = {}
    for path, names in by_file.items():
        with safe_open(path, framework="pt") as handle:
            for name in names:
                shapes[name] = tuple(handle.get_slice(name).get_shape())
    return shapes


def _as_tuple(value: Any) -> Any:
    return tuple(value) if isinstance(value, (list, tuple)) else value


# ---------------------------------------------------------------------------
# Official MAGI-2 arch inference & key mapping
# ---------------------------------------------------------------------------


def infer_magi2_official_arch(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any]:
    """Infer official MAGI-2 architecture hyperparameters directly from safetensors header shapes."""
    layers: dict[int, dict[str, tuple[int, ...]]] = defaultdict(dict)
    for name, shape in shapes.items():
        m = _LAYER_KEY_RE.match(name)
        if m:
            layers[int(m.group(1))][m.group(2)] = shape
    if not layers:
        raise ValueError("Official MAGI-2 checkpoint has no block.layers.* tensors")

    hidden = layers[0]["attention.linear_qkv.weight"][1]
    widths = {i: t["attention.pre_norm.weight"][0] for i, t in layers.items()}
    mm_layers = tuple(sorted(i for i, w in widths.items() if w != hidden))
    moe_layers = tuple(sorted(i for i, t in layers.items() if "mlp.moe_mlp.W_gate_up" in t))
    plain_idx = next((i for i in sorted(layers) if i not in mm_layers), 0)
    plain = layers[plain_idx]
    head_dim = plain["attention.q_norm.weight"][0]
    heads = plain["attention.linear_g.weight"][0]
    num_modality = max(widths.values()) // hidden
    residual_stream_dim = shapes["pre_adapter.video_embedder.weight"][0]

    arch: dict[str, Any] = {
        "num_layers": len(layers),
        "hidden_size": hidden,
        "head_dim": head_dim,
        "num_attention_heads": heads,
        "num_query_groups": (plain["attention.linear_qkv.weight"][0] // head_dim - heads) // 2,
        "mm_layers": mm_layers,
        "moe_layers": moe_layers,
        "num_modality": num_modality,
        "num_stream": residual_stream_dim // hidden,
        "video_in_channels": shapes["pre_adapter.video_embedder.weight"][1],
        "audio_in_channels": shapes["pre_adapter.audio_embedder.weight"][1],
        "text_in_channels": shapes["pre_adapter.text_embedder.weight"][1],
    }
    dense_layer = next((t for t in layers.values() if "mlp.down_proj.weight" in t), None)
    if dense_layer is not None:
        arch["dense_intermediate_size"] = dense_layer["mlp.down_proj.weight"][1]

    if moe_layers:
        moe = layers[moe_layers[0]]
        total_experts, two_inter, _ = moe["mlp.moe_mlp.W_gate_up"]
        moe_head_dim = moe["mlp.moe_mlp.W_down"][1]
        split_merge_dim = moe["mlp.split_linear.weight"][0]
        moe_heads = split_merge_dim // moe_head_dim
        arch.update(
            split_merge_intermediate_size=split_merge_dim if split_merge_dim != hidden else None,
            moe_num_heads=moe_heads,
            moe_num_experts=total_experts // moe_heads,
            moe_expert_intermediate_size=two_inter // 2,
            moe_shared_expert_intermediate_size=moe["mlp.shared_gate_up_proj.weight"][0] // 2,
            moe_modality_expert_intermediate_size=moe["mlp.modality_gate_up_proj.weight"][0] // (2 * num_modality),
        )
    return arch


def resolve_magi2_arch_config(checkpoint_dir: str, config: dict | None = None) -> Magi2ArchConfig:
    """Resolve Magi2ArchConfig from checkpoint shapes and optional JSON/config overrides."""
    inferred = infer_magi2_official_arch(checkpoint_shapes(checkpoint_dir))
    valid_fields = {f.name for f in fields(Magi2ArchConfig)}
    kwargs: dict[str, Any] = {k: v for k, v in inferred.items() if k in valid_fields}

    arch_json = (config or {}).get("arch_json")
    if arch_json and os.path.isfile(arch_json):
        with open(arch_json, encoding="utf-8") as f:
            meta = json.load(f)
        arch_meta = meta.get("arch_config") or {}
        if "use_multimodal_rope" in arch_meta:
            kwargs["use_multimodal_rope"] = bool(arch_meta["use_multimodal_rope"])
        moe_meta = arch_meta.get("moe_config") or {}
        if "top_k" in moe_meta:
            kwargs["moe_top_k"] = int(moe_meta["top_k"])
        if "route_scale" in moe_meta:
            kwargs["moe_route_scale"] = float(moe_meta["route_scale"])

    overrides = (config or {}).get("arch_overrides") or {}
    for k, v in overrides.items():
        if k in valid_fields:
            kwargs[k] = tuple(v) if k in ("mm_layers", "moe_layers", "vae_stride") and isinstance(v, list) else v

    return Magi2ArchConfig(**kwargs)


def check_magi2_official_arch(arch_config: Magi2ArchConfig, checkpoint_dir: str) -> None:
    inferred = infer_magi2_official_arch(checkpoint_shapes(checkpoint_dir))
    mismatched = [
        f"{field}: config {getattr(arch_config, field)!r}, checkpoint {value!r}"
        for field, value in inferred.items()
        if hasattr(arch_config, field) and _as_tuple(getattr(arch_config, field)) != _as_tuple(value)
    ]
    if mismatched:
        raise ValueError(f"Magi2ArchConfig mismatches checkpoint {checkpoint_dir}:\n  " + "\n  ".join(mismatched))


def map_official_key(source_name: str) -> str:
    if source_name.endswith("_scale"):
        return map_official_key(source_name.removesuffix("_scale")) + "_scale"
    name = source_name
    if name.startswith("block.layers."):
        name = "blocks." + name[len("block.layers.") :]
    if name.endswith(".attention.sinks"):
        return name[: -len(".attention.sinks")] + ".attention.attn.sinks"
    if name.endswith(".mlp.gate_up_proj.weight"):
        return name[: -len(".mlp.gate_up_proj.weight")] + ".mlp.up_gate_proj.weight"
    if name.endswith(".mlp.shared_gate_up_proj.weight"):
        return name[: -len(".mlp.shared_gate_up_proj.weight")] + ".mlp.shared_expert_fc1.weight"
    if name.endswith(".mlp.shared_down_proj.weight"):
        return name[: -len(".mlp.shared_down_proj.weight")] + ".mlp.shared_expert_fc2.weight"
    if name.endswith(".mlp.modality_gate_up_proj.weight"):
        return name[: -len(".mlp.modality_gate_up_proj.weight")] + ".mlp.modality_specific_shared_expert_fc1.weight"
    if name.endswith(".mlp.modality_down_proj.weight"):
        return name[: -len(".mlp.modality_down_proj.weight")] + ".mlp.modality_specific_shared_expert_fc2.weight"
    if name.endswith(".moe_mlp.router.weight"):
        return name[: -len(".moe_mlp.router.weight")] + ".moe_mlp.router.gate"
    if name.endswith(".moe_mlp.W_gate_up"):
        return name[: -len(".moe_mlp.W_gate_up")] + ".moe_mlp.experts.w13_weight"
    if name.endswith(".moe_mlp.W_down"):
        return name[: -len(".moe_mlp.W_down")] + ".moe_mlp.experts.w2"
    return name


def is_official_fp32_key(name: str) -> bool:
    return (
        name.startswith(("pre_adapter.", "post_adapter."))
        or ".mhc_" in name
        or name.endswith(
            (
                ".pre_norm.weight",
                ".q_norm.weight",
                ".k_norm.weight",
                ".linear_g.weight",
                ".router.gate",
                ".router.expert_bias",
                ".sinks",
            )
        )
    )


# ---------------------------------------------------------------------------
# Legacy MAGI-2-preview / Refiner arch inference & key mapping
# ---------------------------------------------------------------------------


def infer_magi2_preview_arch(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any]:
    """Infer Preview/Refiner architecture hyperparameters from safetensors shapes."""
    layers: dict[int, dict[str, tuple[int, ...]]] = defaultdict(dict)
    for name, shape in shapes.items():
        m = _LAYER_KEY_RE.match(name)
        if m:
            layers[int(m.group(1))][m.group(2)] = shape
    if not layers:
        raise ValueError("MAGI-2 Preview/Refiner checkpoint has no block.layers.* tensors")

    hidden = layers[0]["attention.linear_qkv.weight"][1]
    widths = {i: t["attention.pre_norm.weight"][0] for i, t in layers.items()}
    mm_layers = tuple(sorted(i for i, w in widths.items() if w != hidden))
    plain = layers[next(i for i in sorted(layers) if i not in mm_layers)]
    head_dim = plain["attention.q_norm.weight"][0]
    heads = plain["attention.linear_g.weight"][0]
    arch: dict[str, Any] = {
        "num_layers": len(layers),
        "hidden_size": hidden,
        "head_dim": head_dim,
        "num_attention_heads": heads,
        "num_query_groups": (plain["attention.linear_qkv.weight"][0] // head_dim - heads) // 2,
        "mm_layers": mm_layers,
        "num_modality": max(widths.values()) // hidden,
        "residual_stream_dim": shapes["pre_adapter.video_embedder.weight"][0],
        "rope_bands": shapes["pre_adapter.rope.bands"][0],
        "rotary_dim": 6 * shapes["pre_adapter.rope.bands"][0],
        "video_in_channels": shapes["pre_adapter.video_embedder.weight"][1],
        "audio_in_channels": shapes["pre_adapter.audio_embedder.weight"][1],
        "text_in_channels": shapes["pre_adapter.text_embedder.weight"][1],
    }
    if "attention.sinks" in plain:
        arch["sink_token_num"] = plain["attention.sinks"][0]
    if "mhc_bias_pre_attn" in plain:
        arch["num_stream"] = plain["mhc_bias_pre_attn"][0]
    if mm_layers:
        dense = layers[mm_layers[0]]["mlp.down_proj.weight"][1]
        arch["dense_intermediate_size"] = dense
        arch["ffn_hidden_size"] = dense
    elif "mlp.down_proj.weight" in plain:
        arch["ffn_hidden_size"] = plain["mlp.down_proj.weight"][1]

    moe = next((t for t in layers.values() if "mlp.moe_mlp.W_gate" in t), None)
    if moe is not None:
        total, moe_head_dim, inter = moe["mlp.moe_mlp.W_gate"]
        split_merge_dim = moe["mlp.split_linear.weight"][0]
        moe_heads = split_merge_dim // moe_head_dim
        arch.update(
            split_merge_intermediate_size=split_merge_dim if split_merge_dim != hidden else None,
            moe_num_heads=moe_heads,
            moe_num_experts=total // moe_heads,
            moe_expert_intermediate_size=inter,
            moe_shared_expert_intermediate_size=moe["mlp.shared_expert_fc1.weight"][0] // 2,
            moe_modality_expert_intermediate_size=moe["mlp.modality_specific_shared_expert_fc1.weight"][0] // (2 * arch["num_modality"]),
        )
    return arch


def load_magi2_resized_meta(checkpoint_dir: str, config: dict | None = None) -> dict[str, Any]:
    candidates: list[str] = []
    if config and config.get("arch_json"):
        candidates.append(str(config["arch_json"]))
    candidates.append(os.path.join(os.path.dirname(os.path.abspath(checkpoint_dir)), "magi2_preview_resized.json"))
    for path in candidates:
        if path and os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                return data
    return {}


def resolve_preview_arch_config(checkpoint_dir: str, config: dict | None = None) -> Magi2PreviewArchConfig:
    inferred = infer_magi2_preview_arch(checkpoint_shapes(checkpoint_dir))
    valid_fields = {f.name for f in fields(Magi2PreviewArchConfig)}
    kwargs: dict[str, Any] = {k: v for k, v in inferred.items() if k in valid_fields}

    meta = load_magi2_resized_meta(checkpoint_dir, config)
    arch_meta = meta.get("arch_config") or {}
    moe_meta = arch_meta.get("moe_config") or {}
    if "top_k" in moe_meta:
        kwargs["moe_top_k"] = int(moe_meta["top_k"])
    if "route_scale" in moe_meta:
        kwargs["moe_route_scale"] = float(moe_meta["route_scale"])
    if "score_func" in moe_meta:
        kwargs["moe_score_func"] = str(moe_meta["score_func"])
    if "route_norm" in moe_meta:
        kwargs["moe_route_norm"] = bool(moe_meta["route_norm"])

    mhc_meta = arch_meta.get("mhc_config") or {}
    if "alpha_init" in mhc_meta:
        kwargs["mhc_alpha_init"] = float(mhc_meta["alpha_init"])

    if not moe_meta and inferred.get("hidden_size") == 6144 and inferred.get("moe_num_heads") == 16:
        kwargs.setdefault("moe_top_k", 8)
        kwargs.setdefault("moe_route_scale", 5.16)

    overrides = (config or {}).get("arch_overrides") or {}
    for k, v in overrides.items():
        if k in valid_fields:
            kwargs[k] = tuple(v) if k in ("mm_layers", "vae_stride") and isinstance(v, list) else v

    return Magi2PreviewArchConfig(**kwargs)


def check_magi2_preview_arch(arch_config: Magi2PreviewArchConfig | Magi2RefinerArchConfig, checkpoint_dir: str) -> None:
    inferred = infer_magi2_preview_arch(checkpoint_shapes(checkpoint_dir))
    mismatched = [
        f"{field}: config {getattr(arch_config, field)!r}, checkpoint {value!r}"
        for field, value in inferred.items()
        if hasattr(arch_config, field) and _as_tuple(getattr(arch_config, field)) != _as_tuple(value)
    ]
    if mismatched:
        raise ValueError(f"{type(arch_config).__name__} mismatches checkpoint {checkpoint_dir}:\n  " + "\n  ".join(mismatched))


def map_preview_key(source_name: str) -> str | None:
    if _RAW_EXPERT_BIAS_RE.match(source_name):
        return None
    name = _EMA_EXPERT_BIAS_RE.sub(r"blocks.\1.mlp.moe_mlp.router.expert_bias", source_name)
    if name.startswith("block.layers."):
        name = "blocks." + name[len("block.layers.") :]
    name = _MHC_PHI_RE.sub(r"\1.mhc_\2.phi_fused", name)
    name = _MHC_PARAM_RE.sub(r"\1.mhc_\4.\2_\3", name)
    name = _SINKS_RE.sub(r"\1.attention.attn.sinks", name)
    name = _MOE_GATE_RE.sub(r"\1.moe_mlp.router.gate", name)
    return name


def map_refiner_key(source_name: str) -> str | None:
    if source_name.startswith("block.layers."):
        return "blocks." + source_name[len("block.layers.") :]
    return source_name


def is_preview_fp32_key(name: str) -> bool:
    return (
        name.startswith(("pre_adapter.", "post_adapter."))
        or ".mhc_" in name
        or name.endswith(
            (
                ".mhc_norm.weight",
                ".pre_norm.weight",
                ".q_norm.weight",
                ".k_norm.weight",
                ".router.gate",
                ".router.expert_bias",
                ".sinks",
            )
        )
    )


def is_preview_rms_norm_key(name: str) -> bool:
    return name.endswith(
        (
            ".final_norm_video.weight",
            ".final_norm_audio.weight",
            ".mhc_norm.weight",
            ".pre_norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        )
    )


# ---------------------------------------------------------------------------
# Tensor transforms & per-unit streaming loader
# ---------------------------------------------------------------------------


def _interleave_grouped_gate_up(w: torch.Tensor, *, num_modality: int) -> torch.Tensor:
    total_out, in_dim = w.shape
    inter = total_out // (2 * num_modality)
    return w.view(num_modality, 2, inter, in_dim).transpose(1, 2).reshape(total_out, in_dim).contiguous()


def _interleave_expert_gate_up(w: torch.Tensor) -> torch.Tensor:
    le, two_inter, d = w.shape
    inter = two_inter // 2
    return w.view(le, 2, inter, d).transpose(1, 2).reshape(le, two_inter, d).contiguous()


def _fuse_preview_w13(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    experts, _, intermediate = gate.shape
    return torch.stack((gate.transpose(1, 2), up.transpose(1, 2)), dim=2).reshape(experts, 2 * intermediate, -1).contiguous()


def _relayout_preview_experts(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    gate_suffix = f".moe_mlp.{_CKPT_W_GATE}"
    up_suffix = f".moe_mlp.{_CKPT_W_UP}"
    down_suffix = f".moe_mlp.{_CKPT_W_DOWN}"
    for name in list(raw.keys()):
        if name not in raw:
            continue
        tensor = raw.pop(name)
        if name.endswith(gate_suffix):
            prefix = name[: -len(gate_suffix)]
            up_tensor = raw.pop(f"{prefix}{up_suffix}")
            state[f"{prefix}.moe_mlp.experts.w13_weight"] = _fuse_preview_w13(tensor, up_tensor)
        elif name.endswith(up_suffix):
            prefix = name[: -len(up_suffix)]
            gate_tensor = raw.pop(f"{prefix}{gate_suffix}")
            state[f"{prefix}.moe_mlp.experts.w13_weight"] = _fuse_preview_w13(gate_tensor, tensor)
        elif name.endswith(down_suffix):
            prefix = name[: -len(down_suffix)]
            state[f"{prefix}.moe_mlp.experts.w2"] = tensor.transpose(1, 2).contiguous()
        else:
            state[name] = tensor
    return state


def unit_key(target_name: str) -> str:
    if target_name.startswith("blocks."):
        parts = target_name.split(".", 2)
        return f"{parts[0]}.{parts[1]}"
    return target_name.split(".", 1)[0]


def unit_sort_key(unit: str) -> tuple[int, int, str]:
    if unit == "pre_adapter":
        return (0, 0, unit)
    if unit.startswith("blocks."):
        return (1, int(unit.split(".", 1)[1]), unit)
    if unit == "post_adapter":
        return (2, 0, unit)
    return (3, 0, unit)


def _read_rows(handle, name: str, *, row_range: tuple[int, int] | None) -> torch.Tensor:
    if row_range is None:
        return handle.get_tensor(name)
    view = handle.get_slice(name)
    total_rows = view.get_shape()[0]
    start, end = row_range
    if end > total_rows:
        raise ValueError(f"{name}: expert shard rows [{start}, {end}) exceed {total_rows}; ep_size mismatches checkpoint")
    return view[start:end]


def stream_magi2_units(
    *,
    checkpoint_dir: str,
    mode: str,
    arch_config: Magi2ArchConfig | Magi2PreviewArchConfig | Magi2RefinerArchConfig,
    shard: Magi2ExpertShard,
    param_dtype: torch.dtype,
    device: torch.device,
    resident_block_indices: frozenset[int] | None,
    adapters_on_device: bool | None,
    pin_cpu: bool = True,
    pin_expert_down_blocks: int = 0,
    max_workers: int = 8,
    moe_backend: str = "native",
    moe_offline_dir: str | None = None,
    attn_offline_dir: str | None = None,
    fast_load: bool = False,
    validate_unit: Callable[[dict[str, torch.Tensor]], None] | None = None,
    pin_host_unit: Callable[[dict[str, torch.Tensor], ThreadPoolExecutor], None] | None = None,
) -> Iterator[tuple[str, dict[str, torch.Tensor] | _UnpinnedCPUWeightMap]]:
    """Stream checkpoint unit-by-unit (pre_adapter, blocks.0..N-1, post_adapter) for WeightModule.load().

    ``fast_load=True`` (or env ``MAGI2_FAST_LOAD=1``) replaces the mmap-backed
    ``safe_open`` reads with :class:`FastSafetensorsReader` (aligned ``preadv`` /
    ``O_DIRECT`` straight into the destination tensors) and overlaps the next
    unit's reads with the current unit's layout prep and ``WeightModule.load``.

    ``moe_backend="mindie_fused"`` (official mode only) converts the raw BF16
    MoE tensors of each MoE block into the packed MXFP4/MXFP8 layout expected
    by MindIE-SD ``fused_mhmoe`` (``blocks.N.mlp.mindie.*``) while streaming.
    ``moe_backend="mindie_fused_w8a8"`` converts every routed and shared/modality
    MoE tensor to OCP MXFP8 instead (all-W8A8 ``local_moe_ffn_w8a8`` path).
    ``moe_backend="mindie_fused_bf16"`` keeps BF16 and emits the MindIE d512
    BF16 kernel layout instead (transposed routed weights + stacked shared).
    Quantization logic lives entirely in LightX2V.

    When ``moe_offline_dir`` is given (msModelSlim offline quantized checkpoint produced
    by ``offline_quant_ckpt.OfflineMindieMoeLoader``), the raw BF16 MoE tensors are not
    read from ``checkpoint_dir``; instead the packed quantized leaves are loaded from the
    offline checkpoint for the local EP row shard (``mindie_fused`` = mixed W4A4/W8A8,
    ``mindie_fused_w8a8`` = all W8A8).
    """
    if moe_backend not in ("native", "mindie_fused", "mindie_fused_w8a8", "mindie_fused_bf16"):
        raise ValueError(f"Unsupported MAGI-2 moe_backend: {moe_backend!r}")
    if moe_backend != "native" and mode != "official":
        raise ValueError("magi2_moe_backend='mindie_fused*' is only supported with the official MAGI-2 loader")
    if mode == "official":
        key_fn = map_official_key
        is_fp32_fn = is_official_fp32_key
        ep_suffixes = _OFFICIAL_EP_SHARD_SUFFIXES
    elif mode == "preview":
        key_fn = map_preview_key
        is_fp32_fn = is_preview_fp32_key
        ep_suffixes = _PREVIEW_EP_SHARD_SUFFIXES
    elif mode == "refiner":
        key_fn = map_refiner_key
        is_fp32_fn = is_preview_fp32_key
        ep_suffixes = ()
    else:
        raise ValueError(f"Unsupported MAGI-2 loader mode: {mode!r}")

    weight_map = read_weight_map(checkpoint_dir)
    units: dict[str, dict[str, list[tuple[str, str]]]] = defaultdict(lambda: defaultdict(list))
    dropped = 0
    for source_name, path in weight_map.items():
        target = key_fn(source_name)
        if not target:
            dropped += 1
            continue
        units[unit_key(target)][path].append((source_name, target))
    is_rank0 = is_main_process()
    if dropped and is_rank0:
        logger.info(f"[magi2] skipped {dropped} raw non-EMA tensor(s) while reading {checkpoint_dir}")

    # Interleaving materializes gate/up in RAM. With partial CPU residency, cache a
    # spread of the otherwise file-backed down projections to avoid cyclic eviction.
    pinned_down = set()
    if mode == "official" and not pin_cpu and pin_expert_down_blocks:
        streamed = [i for i in arch_config.moe_layers if not resident_block_indices or i not in resident_block_indices]
        pinned_down = {streamed[i] for i in uniform_resident_indices(len(streamed), pin_expert_down_blocks)}
    mm_set = set(arch_config.mm_layers)
    moe_set = set(getattr(arch_config, "moe_layers", ()))
    num_modality = arch_config.num_modality
    if moe_backend != "native":
        from lightx2v.models.networks.magi2.mindie_fused_mhmoe import (
            prepare_mindie_bf16_moe_unit,
            quantize_mindie_moe_unit,
            quantize_mindie_w8a8_moe_unit,
            validate_mindie_official_arch,
        )

        validate_mindie_official_arch(arch_config)
        mindie_moe_head_dim = arch_config.split_merge_dim // arch_config.moe_num_heads
        logger.info(
            f"[magi2] mindie MoE backend ({moe_backend}): preparing local BF16 MoE shard while streaming from "
            f"{checkpoint_dir} (ep_rank={shard.ep_rank}, "
            f"local_rows={None if shard.row_range is None else shard.row_range[1] - shard.row_range[0]})"
        )
    offline_loader = None
    if moe_offline_dir is not None:
        if moe_backend not in ("mindie_fused", "mindie_fused_w8a8"):
            raise ValueError(f"moe_offline_dir is only supported with moe_backend='mindie_fused' (mixed) or 'mindie_fused_w8a8' (all W8A8), got {moe_backend!r}")
        from lightx2v.models.networks.magi2.offline_quant_ckpt import OfflineMindieMoeLoader

        offline_kind = "w8a8" if moe_backend == "mindie_fused_w8a8" else "mixed"
        offline_loader = OfflineMindieMoeLoader(
            moe_offline_dir,
            arch_config=arch_config,
            ep_row_range=shard.row_range,
            kind=offline_kind,
            max_workers=int(max_workers),
        )
        # Raw BF16 MoE tensors are replaced by the offline quantized leaves; skip reading them from base.
        raw_moe_suffixes = (
            "mlp.moe_mlp.experts.w13_weight",
            "mlp.moe_mlp.experts.w2",
            "mlp.shared_expert_fc1.weight",
            "mlp.shared_expert_fc2.weight",
            "mlp.modality_specific_shared_expert_fc1.weight",
            "mlp.modality_specific_shared_expert_fc2.weight",
        )
        for b in moe_set:
            uname = f"blocks.{b}"
            drop = {f"{uname}.{sfx}" for sfx in raw_moe_suffixes}
            for path in list(units[uname].keys()):
                kept = [(sn, tn) for (sn, tn) in units[uname][path] if tn not in drop]
                if kept:
                    units[uname][path] = kept
                else:
                    del units[uname][path]
        logger.info(f"[magi2] offline MoE quant checkpoint: kind={offline_kind} ckpt={moe_offline_dir} rows={shard.row_range} moe_layers={len(moe_set)}")

    attn_loader = None
    if attn_offline_dir is not None:
        if mode != "official":
            raise ValueError("attn_offline_dir is only supported for the official MAGI-2 loader")
        from lightx2v.models.networks.magi2.offline_attn_ckpt import OfflineAttnQuantLoader

        attn_loader = OfflineAttnQuantLoader(attn_offline_dir, arch_config=arch_config, max_workers=int(max_workers))
        # Attention QKV/O projections are loaded from the offline MXFP8 checkpoint instead of
        # the base BF16 checkpoint; drop those base tensors from the read plan.
        attn_drop_suffixes = {"attention.linear_qkv.weight", "attention.linear_proj.weight"}
        dropped_attn = 0
        for b in range(int(arch_config.num_layers)):
            uname = f"blocks.{b}"
            if uname not in units:
                continue
            block_units = units[uname]
            for path in list(block_units.keys()):
                kept = []
                for src_name, tgt_name in block_units[path]:
                    suffix = tgt_name[len(uname) + 1 :] if tgt_name.startswith(uname + ".") else ""
                    if suffix in attn_drop_suffixes:
                        dropped_attn += 1
                        continue
                    kept.append((src_name, tgt_name))
                if kept:
                    block_units[path] = kept
                else:
                    del block_units[path]
        logger.info(f"[magi2] offline attention quant checkpoint: ckpt={attn_offline_dir} dropped {dropped_attn} base BF16 attention keys")

    unit_names = sorted(units, key=unit_sort_key)
    total_units = len(unit_names)
    t_start = time.perf_counter()
    try:
        _rank = dist.get_rank() if (dist.is_available() and dist.is_initialized()) else int(os.environ.get("RANK", "-1"))
    except Exception:
        _rank = os.environ.get("RANK", "?")
    _slow_s = float(os.environ.get("MAGI2_LAYER_LOAD_SLOW_S", "60"))
    logger.info(f"[magi2] stream_magi2_units: mode={mode} ckpt={checkpoint_dir} torch_threads={torch.get_num_threads()} OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}")
    _n_layer_slow = 0
    _layer_times: list[tuple[str, float]] = []

    fast_env = os.environ.get("MAGI2_FAST_LOAD", "").strip().lower() in ("1", "true", "yes", "on")
    fast_reader = None
    fast_pool = None
    if fast_load or fast_env:
        from lightx2v.models.networks.magi2.fast_checkpoint_reader import FastSafetensorsReader

        fast_reader = FastSafetensorsReader()
        fast_io_workers = max(8, int(max_workers))
        fast_pool = ThreadPoolExecutor(max_workers=fast_io_workers)
        if is_rank0:
            logger.info(f"[magi2] fast weight load: preadv/O_DIRECT reader, io_workers={fast_io_workers}, unit-prefetch window=2")

    def submit_fast_unit(uname: str):
        flat = []
        for path, entries in units[uname].items():
            for source_name, target_name in entries:
                row_range = shard.row_range if (ep_suffixes and target_name.removesuffix("_scale").endswith(ep_suffixes)) else None
                nbytes = fast_reader.tensor_nbytes(path, source_name, row_range)
                flat.append((nbytes, path, source_name, target_name, row_range))
        # Largest tensors first so the I/O queue is saturated immediately.
        flat.sort(key=lambda item: item[0], reverse=True)
        return [(target_name, fast_pool.submit(fast_reader.read, path, source_name, row_range)) for _, path, source_name, target_name, row_range in flat]

    def read_shard(item: tuple[str, list[tuple[str, str]]]) -> dict[str, torch.Tensor]:
        path, entries = item
        out: dict[str, torch.Tensor] = {}
        with safe_open(path, framework="pt") as handle:
            for source_name, target_name in entries:
                row_range = shard.row_range if (ep_suffixes and target_name.removesuffix("_scale").endswith(ep_suffixes)) else None
                out[target_name] = _read_rows(handle, source_name, row_range=row_range)
        return out

    pending_fast = None
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for unit_idx, uname in enumerate(unit_names, start=1):
            t_unit0 = time.perf_counter()
            unit_by_shard = units[uname]
            block_idx: int | None = int(uname.split(".", 1)[1]) if uname.startswith("blocks.") else None
            if resident_block_indices is not None:
                is_res = (block_idx in resident_block_indices) if block_idx is not None else bool(adapters_on_device)
                unit_device = device if is_res else torch.device("cpu")
            else:
                unit_device = device

            raw: dict[str, torch.Tensor] = {}
            if fast_reader is not None:
                cur_fast = pending_fast if pending_fast is not None else submit_fast_unit(uname)
                pending_fast = None
                if unit_idx < total_units:
                    # Overlap the next unit's device reads with this unit's prep/load.
                    pending_fast = submit_fast_unit(unit_names[unit_idx])
                for target_name, fut in cur_fast:
                    raw[target_name] = fut.result()
            elif len(unit_by_shard) == 1:
                raw.update(read_shard(next(iter(unit_by_shard.items()))))
            else:
                for shard_state in pool.map(read_shard, unit_by_shard.items()):
                    raw.update(shard_state)

            t_read = time.perf_counter()
            if mode == "preview":
                raw = _relayout_preview_experts(raw)

            if validate_unit is not None:
                validate_unit(raw)

            # MindIE fused MoE: consume the raw BF16 MoE tensors of MoE blocks and
            # produce packed MXFP4/MXFP8 uint8 tensors (CPU quantization, then moved).
            packed_unit: dict[str, torch.Tensor] = {}
            if block_idx is not None and block_idx in moe_set and moe_backend != "native":
                if offline_loader is not None:
                    packed_unit = {f"blocks.{block_idx}.mlp.mindie.{leaf}": t for leaf, t in offline_loader.load_layer(block_idx, with_log=(block_idx % 8 == 0)).items()}
                else:
                    prepare_kwargs = dict(
                        prefix=f"blocks.{block_idx}.mlp",
                        hidden_size=arch_config.hidden_size,
                        moe_head_dim=mindie_moe_head_dim,
                        intermediate_size=arch_config.moe_expert_intermediate_size,
                        num_modality=num_modality,
                    )
                    if moe_backend == "mindie_fused":
                        packed_unit = quantize_mindie_moe_unit(raw, **prepare_kwargs)
                    elif moe_backend == "mindie_fused_w8a8":
                        packed_unit = quantize_mindie_w8a8_moe_unit(raw, **prepare_kwargs)
                    else:
                        packed_unit = prepare_mindie_bf16_moe_unit(raw, **prepare_kwargs)

            unit_dict: dict[str, torch.Tensor] = {}
            for name in list(raw.keys()):
                tensor = raw.pop(name)
                dtype = torch.float32 if is_fp32_fn(name) else param_dtype

                if mode == "official":
                    # Quantization scales follow the same EP slice, modality split and SwiGLU permutation as their weights.
                    weight_key = name.removesuffix("_scale")
                    if weight_key != name:
                        dtype = tensor.dtype if tensor.dtype == torch.float8_e4m3fn else torch.float32
                    elif tensor.dtype in (torch.float8_e4m3fn, torch.uint8):
                        if f"{name}_scale" not in raw and f"{name}_scale" not in unit_dict:
                            raise ValueError(f"Missing quantization scales for {name}")
                        dtype = tensor.dtype
                    if name.endswith(".attention.attn.sinks") and tensor.ndim == 1:
                        tensor = tensor.unsqueeze(0)
                    elif weight_key.endswith(".mlp.up_gate_proj.weight"):
                        m_cnt = num_modality if (block_idx is not None and block_idx in mm_set) else 1
                        tensor = _interleave_grouped_gate_up(tensor, num_modality=m_cnt)
                    elif weight_key.endswith(".mlp.shared_expert_fc1.weight"):
                        tensor = _interleave_grouped_gate_up(tensor, num_modality=1)
                    elif weight_key.endswith(".mlp.modality_specific_shared_expert_fc1.weight"):
                        tensor = _interleave_grouped_gate_up(tensor, num_modality=num_modality)
                    elif weight_key.endswith(".moe_mlp.experts.w13_weight"):
                        tensor = _interleave_expert_gate_up(tensor)
                    elif block_idx in pinned_down and name.endswith(".moe_mlp.experts.w2") and unit_device.type == "cpu":
                        tensor = tensor.pin_memory()
                else:
                    if is_preview_rms_norm_key(name):
                        tensor = tensor.to(dtype=dtype) + 1.0

                unit_dict[name] = tensor.to(device=unit_device, dtype=dtype)
            del raw
            for name, tensor in packed_unit.items():
                unit_dict[name] = tensor if unit_device.type == "cpu" else tensor.to(device=unit_device)
            del packed_unit

            if attn_loader is not None and block_idx is not None:
                for rel_name, tensor in attn_loader.load_layer(block_idx, with_log=(block_idx % 8 == 0)).items():
                    full_name = f"blocks.{block_idx}.{rel_name}"
                    unit_dict[full_name] = tensor if unit_device.type == "cpu" else tensor.to(device=unit_device)

            t_prep = time.perf_counter()
            _unit_bytes = sum(t.numel() * t.element_size() for t in unit_dict.values())
            _n_tensors = len(unit_dict)
            if unit_device.type == "cpu" and (not pin_cpu or pin_host_unit is not None):
                if pin_cpu:
                    pin_host_unit(unit_dict, pool)
                yield uname, _UnpinnedCPUWeightMap(unit_dict)
            else:
                yield uname, unit_dict
            t_done = time.perf_counter()

            _read_s = t_read - t_unit0
            _prep_s = t_prep - t_read
            _load_s = t_done - t_prep
            _total_s = t_done - t_unit0
            _layer_times.append((uname, _total_s))
            logger.info(
                f"[magi2][layer-load] rank={_rank} unit={uname} read={_read_s:.2f}s prep={_prep_s:.2f}s "
                f"load={_load_s:.2f}s total={_total_s:.2f}s tensors={_n_tensors} bytes={_unit_bytes / (1024**3):.2f}GiB "
                f"cum={time.perf_counter() - t_start:.1f}s"
            )
            if _total_s > _slow_s:
                _n_layer_slow += 1
                logger.warning(f"[magi2][layer-load][SLOW] rank={_rank} unit={uname} total={_total_s:.2f}s > {_slow_s:.0f}s (read={_read_s:.2f}s prep={_prep_s:.2f}s load={_load_s:.2f}s)")

            if is_rank0 and (unit_idx % 10 == 0 or unit_idx == total_units):
                logger.info(f"[magi2] loaded {unit_idx}/{total_units} units ({uname}) from {checkpoint_dir} in {time.perf_counter() - t_start:.1f}s")

    if _layer_times:
        _slow_items = [(u, t) for u, t in _layer_times if t > _slow_s]
        _top = sorted(_layer_times, key=lambda x: x[1], reverse=True)[:5]
        _top_txt = ", ".join(f"{u}:{t:.2f}s" for u, t in _top)
        logger.info(
            f"[magi2][layer-load][summary] rank={_rank} units={len(_layer_times)} "
            f"sum={sum(t for _, t in _layer_times):.1f}s max={_top[0][1]:.2f}s({_top[0][0]}) "
            f"slow_over_{_slow_s:.0f}s={len(_slow_items)} top5=[{_top_txt}]"
        )
    if fast_reader is not None:
        logger.info(
            f"[magi2] fast weight load done: rank={_rank} reader_workers={fast_pool._max_workers} direct_bytes={fast_reader.bytes_read / (1024**3):.1f}GiB wall={time.perf_counter() - t_start:.1f}s"
        )
        fast_pool.shutdown(wait=False, cancel_futures=True)
        fast_reader.close()
