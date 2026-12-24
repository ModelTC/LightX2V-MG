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

"""Weight-normalized conv layers matching ``dac.nn.layers``.

The published EAR VAE weights were saved through the deprecated
``torch.nn.utils.weight_norm``, which stores ``weight_g``/``weight_v``. The
newer ``torch.nn.utils.parametrizations.weight_norm`` uses different parameter
names, so it cannot be substituted here without breaking checkpoint loading.
"""

from torch import nn
from torch.nn.utils import weight_norm


def WNConv1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.Conv1d(*args, **kwargs))


def WNConvTranspose1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))
