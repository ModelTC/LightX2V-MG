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

"""Data proxy of the MAGI-2 MoE SR: the base data proxy with the SR LR stream and window_dsa.

The base latent is an LR condition stream right after the text: VIDEO modality, diffusion time 0, RoPE at the target
positions it covers. The sequence is dispatched in window_dsa block order, restored on output.
"""

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Optional

import torch
from torch.nn import functional as F

from lightx2v.models.networks.magi2_s5000.config import MoeSrDataProxyConfig
from lightx2v.models.networks.magi2_s5000.model.magi2.enum import Modality
from lightx2v.models.networks.magi2_s5000.model.magi2.modeling import sinusoidal_embedding_1d
from lightx2v.models.networks.magi2_s5000.model.magi2.window_dsa import PairedStream, WindowDSALayout, build_window_dsa_layout

from .data_proxy import Magi2DataProxy, SimplePackedData, SingleData
from .schemas import ModelInput

# Index of the LR stream among the chunks: after the video, audio and text of the main clip.
_LR_CHUNK = 3


@dataclass
class MoeSrModelInput(ModelInput):
    # The low-resolution condition: [N, C, T_lr, H_lr, W_lr] clean latent, its own token stream.
    lr_cond_feat: Optional[torch.Tensor] = None
    # Target latent frames per LR latent frame: 2 double fps (T = 2 T_lr - 1), 1 same fps.
    lr_time_scale: int = 2


def _rope_scale(size: int, ref_size: float) -> float:
    """The RoPE's rescale of an axis of ``size`` positions to a reference of ``ref_size``."""
    return 1.0 if size <= 1 else (ref_size - 1) / (size - 1)


def _lr_spatial_rope(n: int, n_tgt: int, ref_tgt: int, ratio: float) -> tuple[float, float]:
    """(reference size, offset) placing LR token j of n at the centre of the target tokens it covers:
    ratio (j + 1/2) - n_tgt / 2 in centred target coordinates."""
    scale = _rope_scale(n_tgt, ref_tgt)
    if n <= 1:  # the RoPE forces scale 1 and centre 0 on a size-1 axis
        return 1, (ratio - n_tgt) / 2 * scale
    return 1 + ratio * (n - 1) * scale, (ratio * n - n_tgt) / (2 * ratio)


@dataclass
class MoeSrSingleData(SingleData):
    main_duration_audio_term: bool = False
    # [n, C] tokens of the (t, h, w) LR token grid, and the LR latent (H, W) before patchify, which sets the exact
    # spatial ratio to the target.
    lr_cond_tokens: Optional[torch.Tensor] = None
    lr_cond_grid: Optional[tuple[int, int, int]] = None
    lr_cond_latent_hw: Optional[tuple[int, int]] = None
    # Target latent frames per LR latent frame: 2 double fps (T = 2 T_lr - 1), 1 same fps.
    lr_time_scale: int = 2

    # Accepted per-axis LR -> target scale; outside it the LR is mis-sized or mis-tagged (the training SR_LR_RATIO).
    LR_RATIO_RANGE = (Fraction(3, 2), Fraction(5, 2))

    def __post_init__(self) -> None:
        super().__post_init__()
        self.lr_cond_token_num = 0 if self.lr_cond_tokens is None else int(self.lr_cond_tokens.shape[0])
        if self.lr_cond_token_num:
            self._check_lr_geometry()

    def _check_lr_geometry(self) -> None:
        """The LR stream must be the target downsampled in time by lr_time_scale and in space by a ratio in
        LR_RATIO_RANGE, within the latent rounding of either side; anything else would be placed silently off. A
        double-fps SR may also keep the size (ratio 1 on both axes), interpolating frames only."""
        T, H, W = self.t // self.t_patch_size, self.h // self.patch_size, self.w // self.patch_size
        t, h, w = self.lr_cond_grid
        hl, wl = self.lr_cond_latent_hw
        bad = []
        if t * h * w != self.lr_cond_token_num:
            bad.append(f"grid {self.lr_cond_grid} vs {self.lr_cond_token_num} tokens")
        if (hl // self.patch_size, wl // self.patch_size) != (h, w):
            bad.append(f"latent {(hl, wl)} does not patchify to {(h, w)}")
        lo, hi = self.LR_RATIO_RANGE
        same_size = self.lr_spatial_ratio == (1, 1)
        if same_size and self.lr_time_scale == 1:
            bad.append("same size at lr_time_scale=1 leaves the SR nothing to do")
        for axis, n, m, r in (("H", H, h, self.lr_spatial_ratio[0]), ("W", W, w, self.lr_spatial_ratio[1])):
            if not (same_size or lo <= r <= hi):
                bad.append(f"ratio {axis} {float(r):.4f} outside [{float(lo)}, {float(hi)}]")
            elif m < 1 or not Fraction(-1, 2) <= Fraction(n) - r * m <= r / 2:
                bad.append(f"target {axis} {n} vs ratio {float(r):.4f} x LR {m} beyond the latent rounding")
        if self.lr_time_scale not in (1, 2):
            bad.append(f"lr_time_scale {self.lr_time_scale}")
        elif T != self.lr_time_scale * (t - 1) + 1:
            bad.append(f"target T {T} for LR t {t} at lr_time_scale={self.lr_time_scale}")
        if bad:
            raise ValueError("lr_cond geometry: " + "; ".join(bad))

    @property
    def lr_spatial_ratio(self) -> tuple[Fraction, Fraction]:
        """Target latent / LR latent per spatial axis, exact."""
        hl, wl = self.lr_cond_latent_hw
        return Fraction(int(self.h), hl), Fraction(int(self.w), wl)

    @property
    def lr_cond_range(self) -> tuple[int, int]:
        start = self.video_token_num + self.audio_feat_len + self.txt_feat_len
        return start, start + self.lr_cond_token_num

    @property
    def lr_cond_mask(self) -> torch.Tensor:
        mask = torch.zeros(self.total_token_num, dtype=torch.bool, device=self.device)
        start, end = self.lr_cond_range
        mask[start:end] = True
        return mask

    @property
    def total_token_num(self) -> int:
        return super().total_token_num + self.lr_cond_token_num

    @property
    def feat_to_cat(self) -> list[torch.Tensor]:
        return self._with_lr_chunk(super().feat_to_cat, self.lr_cond_tokens)

    @property
    def modality_map_seqlens(self) -> tuple[list[int], list[int]]:
        seqlens, maps = super().modality_map_seqlens
        return self._with_lr_chunk(seqlens, self.lr_cond_token_num), self._with_lr_chunk(maps, Modality.VIDEO)

    @property
    def coords_to_cat(self) -> list[torch.Tensor]:
        coords = super().coords_to_cat
        return self._with_lr_chunk(coords, self._lr_cond_coords() if self.lr_cond_token_num else None)

    @property
    def time_token_sequence(self) -> torch.Tensor:
        sequence = super().time_token_sequence
        if not self.lr_cond_token_num or self.time_channel_dim == 0:
            return sequence
        # A clean condition: diffusion time 0, embedded as the base class embeds every row.
        zeros = torch.zeros(self.lr_cond_token_num, device=self.device)
        rows = zeros.unsqueeze(-1) if self.time_channel_dim == 1 else sinusoidal_embedding_1d(self.time_channel_dim, zeros)
        start = self.lr_cond_range[0]
        return torch.cat([sequence[:start], rows.to(sequence.dtype), sequence[start:]])

    def _with_lr_chunk(self, chunks: list, chunk) -> list:
        if not self.lr_cond_token_num:
            return chunks
        return chunks[:_LR_CHUNK] + [chunk] + chunks[_LR_CHUNK:]

    def _main_duration_sec(self, t_steps: int) -> float:
        duration_sec = self._video_duration_sec(t_steps)
        if self.main_duration_audio_term and self.video_token_num > 0:
            # The span of the 1024-sample audio frames at 44.1 kHz the video would carry, at audio_latent_fps.
            duration_sec = max(duration_sec, math.ceil(duration_sec * 44100 / 1024) / self.audio_latent_fps)
        return max(duration_sec, self._audio_duration_sec(self.audio_feat_len))

    def _lr_cond_coords(self) -> torch.Tensor:
        """RoPE coords of the LR stream at the target positions its tokens cover (training lr_rope="aligned"): each
        spatial axis at r times the target's scale plus the centring offset, r = target latent / LR latent; time at
        the target's positions subsampled by lr_time_scale."""
        T, H, W = self.t // self.t_patch_size, self.h // self.patch_size, self.w // self.patch_size
        ref_hw = (32, 32) if self.spatial_rope_interpolation == "inter" else (H, W)
        t, h, w = self.lr_cond_grid
        ref_h, off_h = _lr_spatial_rope(h, H, ref_hw[0], float(self.lr_spatial_ratio[0]))
        ref_w, off_w = _lr_spatial_rope(w, W, ref_hw[1], float(self.lr_spatial_ratio[1]))
        kt = self.lr_time_scale
        t_pos = self._video_time_positions(T, self._main_duration_sec(T))[::kt][:t]
        if t_pos.shape[0] != t:
            raise ValueError(f"lr_cond has {t} latent frames, the target covers {t_pos.shape[0]} at scale {kt}")
        return self._default_coords((t, h, w), (t, ref_h, ref_w), offset_thw=(0, off_h, off_w), time_positions=t_pos)

    def ref_visual_streams(self) -> list[tuple[int, int, tuple[int, int, int], str]]:
        """(start, end, (t, h, w) token grid, kind) of the LR stream and every reference image / video, in token order;
        kind is "lr_cond", "image" or "video" (a reference image is a 1-frame video)."""
        start, pos = self.lr_cond_range
        streams = [(start, pos, tuple(self.lr_cond_grid), "lr_cond")] if self.lr_cond_token_num else []
        pos += sum(feat.shape[0] for feat in self.ref_audio_feats)
        grids = [((1, *grid), "image") for grid in self.ref_image_grids]
        grids += [(tuple(grid), "video") for grid in self.ref_video_grids]
        for grid, kind in grids:
            n = math.prod(grid)
            if n:
                streams.append((pos, pos + n, grid, kind))
            pos += n
        return streams


class MoeSrDataProxy(Magi2DataProxy):
    single_data_cls = MoeSrSingleData

    def __init__(self, config: MoeSrDataProxyConfig) -> None:
        super().__init__(config)
        # (layout signature, layout) of the last sample: every denoising step of a request reuses it.
        self._layout_cache: Optional[tuple[tuple, WindowDSALayout]] = None

    def _single_data_fields(self, data: MoeSrModelInput, index: int) -> dict[str, Any]:
        fields: dict[str, Any] = {"main_duration_audio_term": self.config.main_duration_audio_term}
        if data.lr_cond_feat is not None:
            feat = data.lr_cond_feat[index : index + 1]
            t_lr, h_lr, w_lr = feat.shape[2:]
            fields.update(
                lr_cond_tokens=self.img2tokens(feat)[0],
                lr_cond_grid=(t_lr // self.t_patch_size, h_lr // self.patch_size, w_lr // self.patch_size),
                lr_cond_latent_hw=(h_lr, w_lr),
                lr_time_scale=data.lr_time_scale,
            )
        return fields

    def _window_dsa_layout(self, packed: SimplePackedData, padded_token_num: int) -> WindowDSALayout:
        if len(packed.items) != 1:
            raise NotImplementedError("window_dsa attention expects one packed sample")
        item: MoeSrSingleData = packed[0]
        patch_nums = (item.t // item.t_patch_size, item.h // item.patch_size, item.w // item.patch_size)
        streams = item.ref_visual_streams()
        lr_streams = [
            PairedStream(s, e, grid, (item.lr_time_scale, *item.lr_spatial_ratio))
            for s, e, grid, kind in streams
            if kind == "lr_cond"
        ]
        signature = (patch_nums, padded_token_num, packed.total_token_num, tuple(streams), tuple(lr_streams), item.device)
        if self._layout_cache is None or self._layout_cache[0] != signature:
            layout = build_window_dsa_layout(
                self.config.window_dsa,
                patch_nums=patch_nums,
                total_token_num=padded_token_num,
                valid_token_num=packed.total_token_num,
                ref_streams=[(s, e, grid) for s, e, grid, _ in streams],
                lr_streams=lr_streams,
                image_ref_streams=[(s, e) for s, e, _, kind in streams if kind == "image"],
                device=item.device,
            )
            self._layout_cache = (signature, layout)
        return self._layout_cache[1]

    def _window_dsa_model_kwargs(self, packed: SimplePackedData, pad_size: int, layout: WindowDSALayout) -> dict[str, Any]:
        lr_cond_mask = F.pad(torch.cat([item.lr_cond_mask for item in packed.items]), (0, pad_size), value=False)
        return dict(lr_cond_mask=lr_cond_mask.index_select(0, layout.token_order), window_dsa_key=layout.key)
