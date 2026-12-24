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

"""The weight layouts of a model's fused kernels, prepared after it loads.

A module whose fused kernels read its weights in a layout of their own defines ``prepare_for_inference() -> bool``:
it lays its loaded weights out for those kernels and reports whether it did. Only they read the weights from then
on, so a model that takes LoRA, whose merge and bypass assume the checkpoint layout, is never prepared.
"""

from __future__ import annotations

from collections import Counter

from torch import nn

from .offload_utils import OffloadMode


def prepare_for_inference(model: nn.Module, offload_mode: OffloadMode) -> dict[str, int]:
    """Prepare each module of *model*, which takes no LoRA, before ``OffloadUtils.setup``; count the prepared ones
    by class.

    Only a model whose every call runs on the accelerator is prepared: from its weights on the device (``GPU``) or
    from its host copy (``ROUNDTRIP``), which a preparation keeps host-safe. Every rank visits the modules in the
    same order, as a SimpleFSDP shard may gather its weight to prepare it.
    """
    prepared: Counter[str] = Counter()
    if offload_mode not in (OffloadMode.GPU, OffloadMode.ROUNDTRIP):
        return dict(prepared)
    for module in model.modules():
        prepare = getattr(module, "prepare_for_inference", None)
        if prepare is not None and prepare():
            prepared[type(module).__name__] += 1
    return dict(prepared)
