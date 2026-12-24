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

"""Kaiser-windowed sinc filters compatible with alias-free-torch 0.0.6.

The implementation follows the Apache-2.0 licensed reference project:
https://github.com/junjun3518/alias-free-torch
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def _kaiser_beta(half_width: float, half_size: int) -> float:
    delta_f = 4 * half_width
    attenuation = 2.285 * (half_size - 1) * math.pi * delta_f + 7.95
    if attenuation > 50.0:
        return 0.1102 * (attenuation - 8.7)
    if attenuation >= 21.0:
        return 0.5842 * (attenuation - 21.0) ** 0.4 + 0.07886 * (attenuation - 21.0)
    return 0.0


def kaiser_sinc_filter1d(cutoff: float, half_width: float, kernel_size: int) -> torch.Tensor:
    """Build the normalized ``[1, 1, kernel_size]`` reference filter."""
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2
    beta = _kaiser_beta(half_width, half_size)
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)

    if even:
        time = torch.arange(-half_size, half_size) + 0.5
    else:
        time = torch.arange(kernel_size) - half_size

    if cutoff == 0:
        filter_ = torch.zeros_like(time)
    else:
        filter_ = 2 * cutoff * window * torch.sinc(2 * cutoff * time)
    filter_ /= filter_.sum()
    return filter_.view(1, 1, kernel_size)


class LowPassFilter1d(nn.Module):
    def __init__(
        self,
        cutoff: float = 0.5,
        half_width: float = 0.6,
        stride: int = 1,
        padding: bool = True,
        padding_mode: str = "replicate",
        kernel_size: int = 12,
    ) -> None:
        super().__init__()
        if cutoff < 0.0:
            raise ValueError("Minimum cutoff must be larger than zero.")
        if cutoff > 0.5:
            raise ValueError("A cutoff above 0.5 does not make sense.")

        self.kernel_size = kernel_size
        self.even = kernel_size % 2 == 0
        self.pad_left = kernel_size // 2 - int(self.even)
        self.pad_right = kernel_size // 2
        self.stride = stride
        self.padding = padding
        self.padding_mode = padding_mode
        self.register_buffer("filter", kaiser_sinc_filter1d(cutoff, half_width, kernel_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channels = x.shape[1]
        if self.padding:
            x = F.pad(x, (self.pad_left, self.pad_right), mode=self.padding_mode)
        return F.conv1d(x, self.filter.expand(channels, -1, -1), stride=self.stride, groups=channels)


def kaiser_sinc_filter2d(cutoff: float, half_width: float, kernel_size: int) -> torch.Tensor:
    """Build the normalized radial ``[1, 1, size, size]`` reference filter."""
    even = kernel_size % 2 == 0
    half_size = kernel_size // 2
    beta = _kaiser_beta(half_width, half_size)

    if even:
        axis = torch.arange(-half_size, half_size) + 0.5
    else:
        axis = torch.arange(kernel_size) - half_size
    grid_y, grid_x = torch.meshgrid(axis, axis, indexing="ij")
    radius = torch.linalg.vector_norm(torch.stack((grid_y, grid_x), dim=-1), dim=-1)
    window = torch.i0(beta * torch.sqrt(1 - (radius / half_size / math.sqrt(2)) ** 2)) / torch.i0(torch.tensor([beta]))

    if cutoff == 0:
        filter_ = torch.zeros_like(radius)
    else:
        filter_ = 2 * cutoff * window * torch.sinc(2 * cutoff * radius)
    filter_ /= filter_.sum()
    return filter_.view(1, 1, kernel_size, kernel_size)


class LowPassFilter2d(nn.Module):
    def __init__(
        self,
        cutoff: float = 0.5,
        half_width: float = 0.6,
        stride: int = 1,
        padding: bool = True,
        padding_mode: str = "replicate",
        kernel_size: int = 12,
    ) -> None:
        super().__init__()
        if cutoff < 0.0:
            raise ValueError("Minimum cutoff must be larger than zero.")
        if cutoff > 0.5:
            raise ValueError("A cutoff above 0.5 does not make sense.")

        self.kernel_size = kernel_size
        self.even = kernel_size % 2 == 0
        self.pad_left = kernel_size // 2 - int(self.even)
        self.pad_right = kernel_size // 2
        self.stride = stride
        self.padding = padding
        self.padding_mode = padding_mode
        self.register_buffer("filter", kaiser_sinc_filter2d(cutoff, half_width, kernel_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channels = x.shape[1]
        if self.padding:
            x = F.pad(x, (self.pad_left, self.pad_right, self.pad_left, self.pad_right), mode=self.padding_mode)
        return F.conv2d(x, self.filter.expand(channels, -1, -1, -1), stride=self.stride, groups=channels)
