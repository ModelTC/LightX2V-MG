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

"""Model-specific contract for the SimpleFSDP sharding pipeline.

Pipeline mechanics in ``builder.py`` are model-agnostic; onboard a new model by
defining a :class:`SimpleFSDPModelSpec` (see ``model/magi2/simple_fsdp.py``) and
registering its factory in ``model/__init__.py``. Specs do not construct the
model — ``inference.model.magi2.build`` owns that path for both eager and sharded runs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import torch.nn as nn
from torch.distributed.device_mesh import DeviceMesh

if TYPE_CHECKING:
    from torch.distributed.checkpoint.storage import StorageReader

    from lightx2v.models.networks.magi2_s5000.config import EngineConfig


@dataclass
class SimpleFSDPModelSpec:
    """Model-specific hooks for a SimpleFSDP run.

    Flow: meta build -> quantize -> shard (experts, then dense) -> materialize
    -> wrap forward -> init/load weights -> recompute leftover meta params ->
    run ``load_state_dict`` post-hooks. Most models only set ``name`` and, if
    MoE, the expert fields.
    """

    # Log prefix (e.g. "magi2").
    name: str

    # The checkpoint's reader.
    storage_reader: Optional[Callable[[nn.Module, EngineConfig], StorageReader]] = None

    # Keys legitimately absent from checkpoints (e.g. rope bands). Other missing
    # keys raise; meta leftovers are recomputed via ``reset_parameters()``.
    rebuildable_keys: frozenset[str] = frozenset()

    # MoE: modules to shard on ``expert_mesh`` (before dense; dense skips them).
    # ``None`` -> single-mesh FSDP.
    expert_modules: Optional[Callable[[nn.Module], Sequence[nn.Module]]] = None

    # Expert shard mesh (e.g. "edp"). Required iff ``expert_modules`` is set.
    expert_mesh: Optional[Callable[[], DeviceMesh]] = None

    # One-line weight-layout blurb for the startup log.
    layout_summary: Optional[Callable[[], str]] = None


SPEC_ATTR = "_simplefsdp_spec"


def get_simplefsdp_spec(model: nn.Module) -> Optional[SimpleFSDPModelSpec]:
    """Return the spec stashed by ``shard_simplefsdp_model``, or ``None`` if eager.

    Lives here (not in ``builder``) so the eager path avoids importing torchtitan.
    """
    return getattr(model, SPEC_ATTR, None)
