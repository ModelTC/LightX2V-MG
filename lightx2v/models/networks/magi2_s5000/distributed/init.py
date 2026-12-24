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

from datetime import timedelta

import torch

from lightx2v.models.networks.magi2_s5000.common import envs, print_rank_0
from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.common.seed import set_random_seed
from lightx2v.models.networks.magi2_s5000.config import Magi2Config
from lightx2v.models.networks.magi2_s5000.distributed.parallel_state import psm


def initialize_distributed(config: Magi2Config):
    """Initialize torch.distributed and core model parallel."""

    device_count = PLATFORM.device_count()
    if torch.distributed.is_initialized():
        if torch.distributed.get_rank() == 0:
            print("> torch distributed already initialized, skipping initialization ...", flush=True)
    else:
        rank = envs.RANK
        world_size = envs.WORLD_SIZE
        if rank == 0:
            print("> initializing torch distributed ...", flush=True)
        if device_count > 0:
            device = rank % device_count
            PLATFORM.set_device(device)
        # nccl/mccl need a device; a CPU-only process has none and talks over gloo instead.
        torch.distributed.init_process_group(
            backend=PLATFORM.dist_backend if device_count > 0 else "gloo",
            world_size=world_size,
            rank=rank,
            timeout=timedelta(minutes=config.engine_config.distributed_timeout_minutes),
        )

    if psm.is_initialized():
        print("model parallel is already initialized")
        return

    tp_size = config.engine_config.tp_size
    pp_size = config.engine_config.pp_size
    cp_size = config.engine_config.cp_size

    psm.create_parallel_group(
        "tp-cp-pp-dp",
        [tp_size, cp_size, pp_size, -1],
        distributed_timeout_minutes=config.engine_config.distributed_timeout_minutes,
    )

    ep_size = config.engine_config.ep_size
    psm.create_parallel_group("ep-edp", [ep_size, -1])


def initialize(config: Magi2Config) -> None:
    """The process's distributed groups and RNG, before anything builds a model."""
    initialize_distributed(config)
    set_random_seed(config.engine_config.seed + 10 * psm.get_local_rank("dp"))
    print_rank_0(f"[magi2] rank {envs.RANK} of {envs.WORLD_SIZE} initialized")
