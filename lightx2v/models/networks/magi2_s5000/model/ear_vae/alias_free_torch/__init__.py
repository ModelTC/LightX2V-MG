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

"""Local compatibility implementation of :mod:`alias_free_torch`.

The public API and resampling math match alias-free-torch 0.0.6.  Keeping the
small implementation in-tree lets avatar jobs use EAR_VAE without changing the
Python environment.
"""

from .act import Activation1d, Activation2d
from .filter import LowPassFilter1d, LowPassFilter2d, kaiser_sinc_filter1d, kaiser_sinc_filter2d
from .resample import DownSample1d, DownSample2d, UpSample1d, UpSample2d

__all__ = [
    "Activation1d",
    "Activation2d",
    "DownSample1d",
    "DownSample2d",
    "LowPassFilter1d",
    "LowPassFilter2d",
    "UpSample1d",
    "UpSample2d",
    "kaiser_sinc_filter1d",
    "kaiser_sinc_filter2d",
]
