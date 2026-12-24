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

from typing import Optional, TypeAlias

import torch
from torch import nn

Coords: TypeAlias = tuple[int, int, int]


def freq_bands(
    num_bands: int, temperature: float = 10000.0, step: int = 2, device: Optional[torch.device] = None
) -> torch.Tensor:
    exp = torch.arange(0, num_bands, step, dtype=torch.int64, device=device).to(torch.float32) / num_bands
    return 1.0 / (temperature**exp)


class ElementWiseFourierEmbed4Axis(nn.Module):
    """4-axis multimodal RoPE over (text, time, h, w).

    Args:
        coords: [L, 10] with column order
            (text, time, h, w, T, H, W, ref_T, ref_H, ref_W)
    Returns:
        emb: [L, 8 * band_dim] where band_dim = dim // 8

    The text axis is encoded raw (no center alignment, no rescale); the time/h/w
    axes reuse the normalization of the 3-axis embedding.
    """

    def __init__(
        self,
        dim: int,
        temperature: float = 10000.0,
        learnable: bool = False,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.dim = dim
        self.band_dim = dim // 8
        if self.band_dim <= 0:
            raise ValueError(f"dim must be at least 8, got {dim}")
        self.temperature = temperature
        self.learnable = learnable
        bands = freq_bands(self.band_dim, temperature=temperature, step=1, device=device).to(dtype)
        if learnable:
            self.bands = nn.Parameter(bands)
        else:
            self.register_buffer("bands", bands)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        text_pos = coords[:, 0]
        thw_pos = coords[:, 1:4]
        sizes = coords[:, 4:7]
        refs = coords[:, 7:10]

        scales = (refs - 1) / (sizes - 1)
        scales[(refs == 1) & (sizes == 1)] = 1
        assert not scales.isnan().any(), "scales has nan"
        assert not scales.isinf().any(), "scales has inf"

        centers = (sizes - 1) / 2
        centers[:, 0] = 0  # do not center the time dimension
        thw_scaled = (thw_pos - centers) * scales

        all_pos = torch.cat([text_pos.unsqueeze(-1), thw_scaled], dim=-1)
        proj = all_pos.unsqueeze(-1) * self.bands

        return torch.cat([proj.sin(), proj.cos()], dim=1).flatten(1)

    def reset_parameters(self):
        bands = freq_bands(self.band_dim, temperature=self.temperature, step=1, device=self.bands.device).to(self.bands.dtype)
        self.bands.copy_(bands)


class ElementWiseFourierEmbed(nn.Module):
    def __init__(
        self,
        dim: int,
        max_res: int = 224,
        temperature: float = 10000.0,
        in_pixels: bool = True,
        linear_bands: bool = False,
        learnable: bool = False,
        device: torch.device = torch.device("cpu"),
        dtype: torch.dtype = torch.float32,
    ):
        """
        Args:
            dim: output feature dimension, total number of channels, must be divisible by 6
            max_res: maximum pixel-frequency resolution, used to build the pixel-domain frequency bands
            temperature: temperature parameter for the inverse-frequency mode
            in_pixels: True -> use pixel frequency bands, False -> use inverse frequency bands
            linear_bands: whether the pixel frequency bands are linearly spaced
            learnable: whether to make the frequency bands a trainable parameter
        """
        super().__init__()
        self.dim = dim
        self.in_pixels = in_pixels
        self.learnable = learnable
        self.temperature = temperature
        self.max_res = max_res
        self.linear_bands = linear_bands
        self.device = device
        self.dtype = dtype
        # make the frequency bands a trainable parameter or register them as a buffer
        bands = self.get_default_bands()
        if self.learnable:
            self.bands = nn.Parameter(bands)
        else:
            self.register_buffer("bands", bands)

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        """
        Args:
            coords: [L,9], column order is (time, row, col, T, H, W, ref_T, ref_H, ref_W)
        Returns:
            emb: [L, dim] element-wise Fourier embedding
        """
        # use slicing instead of unbind + stack to reduce intermediate tensors
        coords_xyz = coords[:, :3]  # [L,3] -> (t, h, w)
        sizes = coords[:, 3:6]  # [L,3] -> (T, H, W)
        refs = coords[:, 6:9]  # [L,3] -> (ref_T, ref_H, ref_W)

        # compute the scaling factor
        scales = (refs - 1) / (sizes - 1)  # [L,3]

        # NOTE: for points where both ref and size are 1 the scale is fixed to 1; anything else errors out
        scales[(refs == 1) & (sizes == 1)] = 1
        assert not scales.isnan().any(), "scales has nan"
        assert not scales.isinf().any(), "scales has inf"

        # center alignment, only for the h, w dims, not for the t dim
        centers = (sizes - 1) / 2  # [L,3]
        centers[:, 0] = 0  # do not center the time dimension
        coords_xyz = coords_xyz - centers  # [L,3]

        # project onto the frequency bands in one shot: [L,3,B]
        proj = coords_xyz.unsqueeze(-1) * scales.unsqueeze(-1) * self.bands

        # compute sin & cos and concatenate
        sin_proj = proj.sin()  # [L,3,B]
        cos_proj = proj.cos()

        return torch.cat((sin_proj, cos_proj), dim=1).flatten(1)

    def reset_parameters(self):
        bands = self.get_default_bands()
        self.bands.copy_(bands)

    def get_default_bands(self):
        if self.in_pixels:
            raise NotImplementedError("in_pixels are not implemented yet")
        else:
            bands = freq_bands(self.dim // 8, temperature=self.temperature, step=1, device=self.device).to(self.dtype)
        return bands


def to_4axis_coords(coords: torch.Tensor, text_pos: torch.Tensor, zero_thw: bool = False) -> torch.Tensor:
    """Turn 9-dim (t, h, w, T, H, W, ref_T, ref_H, ref_W) coords into 10-dim
    multimodal coords by prepending a text-axis position.

    Text tokens carry their position on the text axis only, so their time/h/w
    positions are zeroed out.
    """
    thw_pos = coords[:, :3]
    if zero_thw:
        thw_pos = torch.zeros_like(thw_pos)
    return torch.cat([text_pos.unsqueeze(-1), thw_pos, coords[:, 3:]], dim=-1)


def get_coords(
    shape: Coords,
    ref_feat_shape: Coords,
    offset_thw: Coords = (0, 0, 0),
    device: torch.device = torch.device("cpu"),
    dtype: torch.dtype = torch.float32,
    time_positions: Optional[torch.Tensor] = None,
):
    """
    Build the feature-grid coordinates together with their original and reference size metadata.
    Args:
        feat_shape: [T, H, W] original feature-map size
        ref_feat_shape: [T_ref, H_ref, W_ref] reference feature-map size
        device: device the coordinate tensors live on
        time_positions: optional 1D tensor (length == ori_t) used in place of the default arange(ori_t)
                        as the time-dimension coordinates. Together with ref_t == ori_t this bypasses the linear rescale.
    Returns:
        coords: tensor of shape (T*H*W, 9) containing (t, h, w, T, H, W, ref_T, ref_H, ref_W)
    """
    ori_t, ori_h, ori_w = shape
    ref_t, ref_h, ref_w = ref_feat_shape

    offset_t, offset_h, offset_w = offset_thw
    # build the index ranges
    if time_positions is None:
        time_rng = torch.arange(ori_t, device=device, dtype=dtype) + offset_t
    else:
        time_rng = time_positions.to(device=device, dtype=dtype) + offset_t
    height_rng = torch.arange(ori_h, device=device, dtype=dtype) + offset_h
    width_rng = torch.arange(ori_w, device=device, dtype=dtype) + offset_w

    # meshgrid to build the 3D grid (T, H, W)
    time_grid, height_grid, width_grid = torch.meshgrid(time_rng, height_rng, width_rng, indexing="ij")

    # stack and flatten
    coords_grid = torch.stack([time_grid, height_grid, width_grid], dim=-1)
    coords_flat = coords_grid.reshape(-1, 3)

    # build and broadcast the size metadata
    meta = torch.tensor([ori_t, ori_h, ori_w, ref_t, ref_h, ref_w], device=device, dtype=dtype)
    meta_expanded = meta.expand(coords_flat.size(0), -1)

    # concatenate and return
    return torch.cat([coords_flat, meta_expanded], dim=-1)
