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

"""The environment variables the runtime reads, all of them read once here (the checkpoint and model directories
are the ``MAGI2_*`` paths of :mod:`inference.config`)."""

import os

_TRUE = frozenset({"1", "true", "yes", "y", "on", "enabled"})
_FALSE = frozenset({"0", "false", "no", "n", "off", "disabled"})


def _bool(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    return True if value in _TRUE else False if value in _FALSE else default


# Process topology, written per worker by torchrun.
RANK = int(os.environ.get("RANK", 0))
LOCAL_RANK = int(os.environ.get("LOCAL_RANK", 0))
WORLD_SIZE = int(os.environ.get("WORLD_SIZE", 1))

# Grouped GEMM backend of the BF16 linears: torch | sonic.
MAGI2_GROUPED_GEMM_BACKEND = os.environ.get("MAGI2_GROUPED_GEMM_BACKEND", "sonic")

# Threaded safetensors reader; false falls back to stock safetensors.
MAGI2_FAST_SAFETENSORS = _bool("MAGI2_FAST_SAFETENSORS", True)
# Reader threads per rank, and their read chunk in MiB, for the fast safetensors path.
MAGI2_LOAD_THREADS = int(os.environ.get("MAGI2_LOAD_THREADS", 16))
MAGI2_LOAD_CHUNK_MB = int(os.environ.get("MAGI2_LOAD_CHUNK_MB", 64))
