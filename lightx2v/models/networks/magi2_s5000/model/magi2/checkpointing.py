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

"""Loading of the quantized magi2 checkpoints, one safetensors dir per EP rank: ``<load>/ep_size_<E>/ep_rank_<R>``."""

from __future__ import annotations

import json
import os

import torch

from lightx2v.models.networks.magi2_s5000.config import EngineConfig
from lightx2v.models.networks.magi2_s5000.model.magi2 import fast_safetensors
from lightx2v.models.networks.magi2_s5000.distributed import psm
from lightx2v.models.networks.magi2_s5000.common import print_rank_0

# Training-checkpoint prefixes in front of the module keys.
_KEY_PREFIXES = ("ema_param.ema_param.", "ema_param.", "model.", "main_param.main_param.", "main_param.")
_CACHE_METADATA_FILENAME = "magi2_inference_cache_metadata.json"

def ep_rank_dir(pretrained_folder: str) -> str:
    """This EP rank's dir of the checkpoint, which has to be in the run's EP layout."""
    ep_size = psm.get_world_size("ep")
    ep_rank = psm.get_local_rank("ep") if ep_size > 1 else 0
    path = os.path.join(pretrained_folder, f"ep_size_{ep_size}", f"ep_rank_{ep_rank:05d}")
    if not os.path.isdir(path):
        layouts = sorted(n for n in os.listdir(pretrained_folder) if n.startswith("ep_size_")) if os.path.isdir(pretrained_folder) else []
        raise FileNotFoundError(f"{path!r} does not exist (EP layouts there: {layouts or 'none'}); run with that ep_size")
    return path


def _weight_map(checkpoint_dir: str) -> dict[str, str]:
    """Key -> safetensors file name of ``checkpoint_dir`` (``model.safetensors.index.json`` or all ``*.safetensors``)."""
    index = os.path.join(checkpoint_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return json.load(f)["weight_map"]
    return {
        key: name
        for name in sorted(os.listdir(checkpoint_dir))
        if name.endswith(".safetensors")
        for key in fast_safetensors.read_header(os.path.join(checkpoint_dir, name))
    }


def _read_safetensors_dir(checkpoint_dir: str, group, skip=frozenset()) -> dict[str, torch.Tensor]:
    """Every tensor of ``checkpoint_dir`` but the ``skip`` keys on the CPU. The dense tensors are the same on every
    EP rank, so the ranks of ``group`` on one host read each of them once."""
    keys_by_shard: dict[str, list[str]] = {}
    for key, shard in _weight_map(checkpoint_dir).items():
        if key not in skip:
            keys_by_shard.setdefault(os.path.join(checkpoint_dir, shard), []).append(key)
    return fast_safetensors.load_tensors(keys_by_shard, shared=lambda key: ".moe_mlp." not in key, group=group)


def _strip_prefix(key: str) -> str:
    for prefix in _KEY_PREFIXES:
        if key.startswith(prefix):
            return key[len(prefix) :]
    return key


def _balanced_moe_keys(model: torch.nn.Module) -> dict[str, tuple[list[tuple[int, int]], int]]:
    """Model key -> (slot sources, experts a head) of every expert tensor of a MoE whose heads are dealt in the
    balanced layout (``CoreMultiHeadMoE.slot_sources``): each local head slot's rows come from the (EP rank, slot)
    of the padded layout the checkpoint was saved in."""
    out = {}
    for name, module in model.named_modules():
        sources = getattr(module, "slot_sources", None)
        if not sources:
            continue
        prefix = f"{name}." if name else ""
        rows = module.local_flatten_num_experts
        for key, value in module.state_dict().items():
            if value.dim() and value.shape[0] == rows:
                out[prefix + key] = (sources, module.num_experts)
    return out


def _read_balanced_moe(load_root: str, ep_size: int, raw_keys: dict[str, str], wanted: dict) -> dict[str, torch.Tensor]:
    """The balanced MoE tensors (``wanted``: model key -> (slot sources, experts a head)), each local slot's rows read
    from the EP rank directory that stores that head in the padded layout. ``raw_keys``: model key -> checkpoint key."""
    by_source: dict[tuple[int, int], list[str]] = {}
    for key, (sources, _) in wanted.items():
        for slot, source in enumerate(sources):
            by_source.setdefault(source, []).append(key)
    parts: dict[str, dict[int, torch.Tensor]] = {key: {} for key in wanted}
    maps: dict[int, dict[str, str]] = {}
    for (rank, slot), keys in sorted(by_source.items()):
        directory = os.path.join(load_root, f"ep_size_{ep_size}", f"ep_rank_{rank:05d}")
        weight_map = maps.setdefault(rank, _weight_map(directory))
        keys_by_shard: dict[str, list[str]] = {}
        for key in keys:
            keys_by_shard.setdefault(os.path.join(directory, weight_map[raw_keys[key]]), []).append(raw_keys[key])
        experts = {raw_keys[key]: wanted[key][1] for key in keys}
        loaded = fast_safetensors.load_tensors(keys_by_shard, rows=lambda raw, shape: (slot * experts[raw], experts[raw]))
        for key in keys:
            for local_slot, source in enumerate(wanted[key][0]):
                if source == (rank, slot):
                    parts[key][local_slot] = loaded[raw_keys[key]]
    return {key: torch.cat([slots[i] for i in range(len(slots))]) for key, slots in parts.items()}


def _router_bias_takes_ema(checkpoint_dir: str) -> bool:
    """Inference routes on ``expert_bias`` alone; it takes the EMA twin unless the checkpoint says its trainable
    weights are the main (non-EMA) ones."""
    try:
        with open(os.path.join(checkpoint_dir, _CACHE_METADATA_FILENAME), encoding="utf-8") as f:
            source = str(json.load(f).get("trainable_param_source", "")).strip().lower()
    except (OSError, ValueError):
        return True
    return source not in ("main", "main_param", "main_param.main_param", "model")


def load_state_dict_from_checkpoint(model: torch.nn.Module, engine_config: EngineConfig) -> dict[str, torch.Tensor]:
    load_dir = ep_rank_dir(engine_config.load)
    print_rank_0(f"Loading magi2 safetensors from {load_dir}")
    ep_group = psm.get_parallel_group("ep") if psm.get_world_size("ep") > 1 else None
    balanced = _balanced_moe_keys(model)
    raw_keys = {_strip_prefix(raw): raw for raw in _weight_map(load_dir)} if balanced else {}
    raw_keys = {key: raw for key, raw in raw_keys.items() if key in balanced}
    loaded = _read_safetensors_dir(load_dir, ep_group, skip=frozenset(raw_keys.values()))
    if balanced:
        if set(raw_keys) != set(balanced):
            raise RuntimeError(f"{load_dir}: balanced MoE keys missing from the checkpoint: {sorted(set(balanced) - set(raw_keys))[:5]}")
        print_rank_0(f"Reading {len(balanced)} MoE expert tensors in the balanced head layout")
        loaded.update({raw_keys[key]: value for key, value in _read_balanced_moe(engine_config.load, psm.get_world_size("ep"), raw_keys, balanced).items()})

    target = model.state_dict()
    state_dict: dict[str, torch.Tensor] = {}
    for key, value in loaded.items():
        key = _strip_prefix(key)
        if key not in target:
            continue
        want = target[key]
        if tuple(value.shape) != tuple(want.shape):
            raise RuntimeError(f"{load_dir}: {key} has shape {tuple(value.shape)}, the model {tuple(want.shape)}")
        if value.dtype != want.dtype and value.is_floating_point() and want.is_floating_point():
            value = value.to(want.dtype)
        state_dict[key] = value

    if _router_bias_takes_ema(load_dir):
        for key in [k for k in state_dict if k.endswith("moe_mlp.router.expert_bias_ema")]:
            state_dict[key[: -len("_ema")]] = state_dict[key].clone()
    return state_dict


def load_model_checkpoint(model_name: str, model, engine_config: EngineConfig):
    """Populate the weights of a model built by :func:`inference.model.magi2.build.build_model`."""
    if engine_config.enable_simple_fsdp:
        from lightx2v.models.networks.magi2_s5000.distributed.simple_fsdp.builder import load_simplefsdp_weights

        return load_simplefsdp_weights(model, engine_config)

    state_dict = load_state_dict_from_checkpoint(model, engine_config)
    missing, unexpected = model.load_state_dict(state_dict, strict=False, assign=True)
    if missing:
        raise RuntimeError(f"{model_name}: checkpoint {engine_config.load} is missing {len(missing)} tensors: {missing[:10]}")
    print_rank_0(f"Loaded {model_name} checkpoint ({len(state_dict)} tensors, unexpected: {unexpected})")
    return model
