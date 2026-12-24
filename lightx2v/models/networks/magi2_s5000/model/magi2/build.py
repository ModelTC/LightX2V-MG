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

"""Building a MAGI-2 transformer: the modules, their W8A8 form, the SimpleFSDP shards and the checkpoint."""

import contextlib
import gc

import torch
from torch import nn

from lightx2v.models.networks.magi2_s5000.common import print_mem_info_rank_0, print_model_size, print_rank_0
from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.common.seed import no_uninitialized_memory_fill
from lightx2v.models.networks.magi2_s5000.config import EngineConfig, ModelConfig
from lightx2v.models.networks.magi2_s5000.distributed import psm

from .checkpointing import load_model_checkpoint
from .modeling import Transformer
from .moe_sr import MoeSrTransformer
from .quant.quant_model import convert_to_w8a8
from .simple_fsdp import get_simplefsdp_spec


def build_model(
    name: str, model_cls: type[nn.Module], model_config: ModelConfig, engine_config: EngineConfig, move_to_device: bool
) -> nn.Module:
    """A W8A8 MAGI-2 model with its checkpoint loaded, on the device or (``move_to_device=False``) on the host.

    SimpleFSDP builds the modules on meta and the shards take their weights straight from the checkpoint; without
    it every rank builds and loads the whole model.
    """
    from lightx2v.models.networks.magi2_s5000.model.magi2.dev_bf16 import convert_to_dev_bf16, dev_bf16_enabled

    dev_bf16 = dev_bf16_enabled() and name == "magi2-base"
    sharded = engine_config.enable_simple_fsdp
    # Quantization replaces the build's bf16 weights unwritten, and the checkpoint overwrites the rest.
    with no_uninitialized_memory_fill(), torch.device("meta") if sharded else contextlib.nullcontext():
        if dev_bf16:
            model = convert_to_dev_bf16(model_cls(model_config), model_config)
        else:
            model = convert_to_w8a8(model_cls(model_config))

    if sharded:
        from lightx2v.models.networks.magi2_s5000.distributed.simple_fsdp.builder import shard_simplefsdp_model

        model = shard_simplefsdp_model(get_simplefsdp_spec(engine_config, name), model, engine_config)
    print_model_size(model, prefix=f"[{name}] cp rank {psm.get_local_rank('cp')}: ", print_func=print_rank_0)

    model = load_model_checkpoint(name, model, engine_config)
    if dev_bf16:
        import os as _os

        from lightx2v.models.networks.magi2_s5000.model.magi2.dev_bf16 import ExpertStreamer, load_dev_experts

        streamer = ExpertStreamer()
        gpu_layers = int(_os.environ.get("MAGI2_EXPERT_GPU_LAYERS", "4"))
        load_dev_experts(model, engine_config.load, streamer, gpu_layers)
        model._dev_expert_streamer = streamer  # keep hooks and buffers alive
    if move_to_device:
        # CPU offload copies the weights into pinned buffers allocated with torch.empty.
        with no_uninitialized_memory_fill():
            model.to(PLATFORM.device())
        print_mem_info_rank_0(f"[{name}] loaded")
    else:
        print_rank_0(f"[{name}] loaded on the host")
    model.eval()
    model.requires_grad_(False)
    gc.collect()
    PLATFORM.empty_cache()
    return model


def build_base(model_config: ModelConfig, engine_config: EngineConfig, move_to_device: bool = True) -> nn.Module:
    """The 400B MoE base."""
    return build_model("magi2-base", Transformer, model_config, engine_config, move_to_device)


def build_moe_sr(model_config: ModelConfig, engine_config: EngineConfig, move_to_device: bool = True) -> nn.Module:
    """The MoE super-resolution model."""
    return build_model("magi2-moe-sr", MoeSrTransformer, model_config, engine_config, move_to_device)
