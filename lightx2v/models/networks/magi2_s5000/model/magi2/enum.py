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

from enum import Enum, IntEnum


class MLPActivationType(Enum):
    """Enumeration of supported activation functions for MLP"""

    RELU = "relu"
    GELU = "gelu"
    SILU = "silu"
    SIGMOID = "sigmoid"
    BILINEAR = "bilinear"
    SWIGLU7 = "swiglu7"
    GELU7 = "gelu7"
    RELU2 = "relu2"
    NATIVE_SWIGLU = "native_swiglu"


class Modality(IntEnum):
    VIDEO = 0
    AUDIO = 1
    TEXT = 2
    # Special marker modality used ONLY at input to identify time tokens.
    # The model will remap TIME -> TEXT internally before passing to ModalityDispatcher,
    # so we do NOT need to increase num_modality or change parameter shapes.
    TIME = 3
