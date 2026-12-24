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

import contextlib
import random

import numpy as np
import torch

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM


def set_random_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    PLATFORM.manual_seed_all(seed)


@contextlib.contextmanager
def no_uninitialized_memory_fill():
    """Let ``torch.empty`` leave what it allocates untouched, for tensors written in full before they are read: a
    fill commits every page, and a model built on the host would hold all of its unquantized weights at once,
    before they are quantized."""
    fill = torch.utils.deterministic.fill_uninitialized_memory
    torch.utils.deterministic.fill_uninitialized_memory = False
    try:
        yield
    finally:
        torch.utils.deterministic.fill_uninitialized_memory = fill
