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

from __future__ import annotations

import torch.nn as nn
from torch.distributed.checkpoint.storage import StorageReader
from torch.distributed.device_mesh import DeviceMesh

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.config import EngineConfig
from lightx2v.models.networks.magi2_s5000.distributed import psm
from lightx2v.models.networks.magi2_s5000.distributed.simple_fsdp import SimpleFSDPModelSpec

from .modeling import CoreMultiHeadMoE

# ``ElementWiseFourierEmbed.bands`` is config-derived; the loader skips it. Built
# with an explicit ``device=``, so it survives the meta build.
REBUILDABLE_KEYS = frozenset({"pre_adapter.rope.bands"})


def _storage_reader(model: nn.Module, engine_config: EngineConfig) -> StorageReader:
    """This EP rank's dir of the per-EP-rank quantized checkpoint, or the flat release dir in dev-bf16 mode."""
    from lightx2v.models.networks.magi2_s5000.model.magi2.checkpointing import ep_rank_dir
    from lightx2v.models.networks.magi2_s5000.model.magi2.dev_bf16 import dev_bf16_enabled, make_dev_reader_cls
    from lightx2v.models.networks.magi2_s5000.distributed.simple_fsdp.dcp_loader import SafetensorsDirReader

    if dev_bf16_enabled():
        return make_dev_reader_cls()(engine_config.load)
    return SafetensorsDirReader(ep_rank_dir(engine_config.load))


def get_simplefsdp_spec(engine_config: EngineConfig, name: str = "magi2") -> SimpleFSDPModelSpec:
    """SimpleFSDP spec for a MAGI-2 ``Transformer`` (EP x FSDP, orthogonal to CP)."""

    def expert_modules(model: nn.Module) -> list[nn.Module]:
        return [m for m in model.modules() if isinstance(m, CoreMultiHeadMoE)]

    world = psm.get_world_size()
    ep_size = int(engine_config.ep_size)
    if world % ep_size != 0:
        raise ValueError(f"SimpleFSDP: world_size ({world}) must be divisible by ep_size ({ep_size}).")
    edp_size = world // ep_size  # FSDP degree within an ep group

    def expert_mesh() -> DeviceMesh:
        return DeviceMesh.from_group(psm.get_parallel_group("edp"), PLATFORM.device_type, mesh_dim_names=("fsdp",))

    from lightx2v.models.networks.magi2_s5000.model.magi2.dev_bf16 import dev_bf16_enabled

    # Dev-bf16: the expert tensors are not parameters (dev_bf16.load_dev_experts owns them), so there is
    # nothing to put on the expert mesh.
    return SimpleFSDPModelSpec(
        name=name,
        storage_reader=_storage_reader,
        rebuildable_keys=REBUILDABLE_KEYS,
        # MoE experts: already EP-sharded at build; additionally FSDP over edp.
        expert_modules=None if (dev_bf16_enabled() and name == "magi2") else expert_modules,
        # ``Transformer.__init__`` already created the ``ep-edp`` mesh.
        expert_mesh=expert_mesh,
        layout_summary=lambda: (
            f"MoE: ep={ep_size} x fsdp(edp)={edp_size} (edp ranks={psm.get_global_ranks('edp')})"
        ),
    )

