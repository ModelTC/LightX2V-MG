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

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class ModelInput:
    x_t: torch.Tensor
    audio_x_t: torch.Tensor
    audio_feat_len: torch.Tensor | list[int]
    txt_feat: torch.Tensor
    txt_feat_len: torch.Tensor | list[int]
    t: torch.Tensor
    per_token_video_t: Optional[torch.Tensor] = None
    per_token_audio_t: Optional[torch.Tensor] = None
    # Clean reference latents, shared by every sample of the batch, in slot order within each kind: audio [L, 64],
    # image [1, C, 1, h, w], video [1, C, T, h, w].
    ref_audio_feats: list[torch.Tensor] = field(default_factory=list)
    ref_image_feats: list[torch.Tensor] = field(default_factory=list)
    ref_video_feats: list[torch.Tensor] = field(default_factory=list)
    # The video slot each reference audio is the track of, -1 for a standalone audio.
    ref_audio_video_indices: list[int] = field(default_factory=list)
