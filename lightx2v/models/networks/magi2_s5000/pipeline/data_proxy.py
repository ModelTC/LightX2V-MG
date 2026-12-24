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

import os
import math
from dataclasses import dataclass, field
from itertools import chain
from typing import Any, Literal, Optional

import torch
import torch.distributed as dist
from einops import rearrange
from torch.nn import functional as F

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.config import DataProxyConfig
from lightx2v.models.networks.magi2_s5000.distributed import psm
from lightx2v.models.networks.magi2_s5000.distributed.ulysses import even_split_sizes
from lightx2v.models.networks.magi2_s5000.model.magi2.element_wise_rope import get_coords, to_4axis_coords
from lightx2v.models.networks.magi2_s5000.model.magi2.enum import Modality
from lightx2v.models.networks.magi2_s5000.model.magi2.modeling import VarlenHandler, sinusoidal_embedding_1d
from lightx2v.models.networks.magi2_s5000.model.magi2.window_dsa import PackedWindowDSALayout, WindowDSALayout, build_packed_window_dsa_layout

from .schemas import ModelInput

# Window_dsa layouts the base proxy keeps, one per packed shape (the dense and the sparse steps pack their own).
_WINDOW_DSA_LAYOUTS = 4


def _to_int(value: int | torch.Tensor) -> int:
    if isinstance(value, torch.Tensor):
        return int(value.detach().reshape(-1)[0].item())
    return int(value)


def _pad_cat(
    tensors: list[torch.Tensor], device: torch.device, dtype: torch.dtype, row_range: tuple[int, int] | None = None
) -> torch.Tensor:
    """Rows ``[lo, hi)`` of ``cat(tensors)`` with channels zero-padded to the widest, written straight into one
    buffer; rows past the tensors (EP/CP alignment padding) stay zero."""
    if not tensors:
        return torch.empty(0, 0, device=device, dtype=dtype)
    lo, hi = (0, sum(t.shape[0] for t in tensors)) if row_range is None else row_range
    ret_val = torch.zeros(hi - lo, max(t.shape[-1] for t in tensors), device=device, dtype=dtype)
    offset = 0
    for tensor in tensors:
        start, end = max(offset, lo), min(offset + tensor.shape[0], hi)
        if start < end:
            ret_val[start - lo : end - lo, : tensor.shape[-1]] = tensor[start - offset : end - offset]
        offset += tensor.shape[0]
    return ret_val


def _segment_paint(
    values: list[int], seqlens: list[int], dtype: torch.dtype, device: torch.device, output_size: int
) -> torch.Tensor:
    mapping = torch.empty(output_size, dtype=dtype, device=device)
    offset = 0
    for value, seqlen in zip(values, seqlens):
        mapping[offset : offset + seqlen] = int(value)
        offset += seqlen
    return mapping


def _seqlens2cu_seqlens(seqlens: list[int], device: torch.device | None = None) -> torch.Tensor:
    seqlens_tensor = torch.tensor(seqlens, dtype=torch.int32, device=device)
    return F.pad(torch.cumsum(seqlens_tensor, dim=0), (1, 0))


# MAGI2_PAD_ALIGN (diagnostic): a larger multiple adds padding rows, changing every rank's row count while the real
# tokens' math stays the same, to test how sensitive the output is to the GEMM shapes alone.
EP_CP_PAD_ALIGN = int(os.environ.get("MAGI2_PAD_ALIGN", "48"))


def ep_cp_padded_len(token_num: int) -> int:
    """The multiple of ``EP_CP_PAD_ALIGN`` above *token_num*: the length an EP/CP group pads its sequence to.

    Strictly above, so the sequence always ends with a pad segment, even when already aligned: the attention cost
    replay prices the last segment under EP/CP as the pad."""
    return (token_num // EP_CP_PAD_ALIGN + 1) * EP_CP_PAD_ALIGN


@dataclass
class SingleData:
    """One sample's rows in token order: the target video, its audio, the text, the reference audios, images and
    videos, and the diffusion-time token when the config adds one. RoPE times video and audio on one clock over the
    clip's duration, and each reference after it on the same clock."""

    video_x_t: torch.Tensor
    audio_x_t: torch.Tensor
    audio_feat_len: int
    txt_feat: torch.Tensor
    txt_feat_len: int
    t: int
    h: int
    w: int
    patch_size: int
    t_patch_size: int
    spatial_rope_interpolation: Literal["inter", "extra"]
    diffusion_t: Optional[torch.Tensor] = None
    per_token_video_t: Optional[torch.Tensor] = None
    per_token_audio_t: Optional[torch.Tensor] = None
    time_channel_dim: int = 0
    vae_first_latent_is_image: bool = True
    audio_latent_fps: float = 25.0
    video_fps: float = 25.0
    video_latent_stride: float = 8.0
    time_pos_fps: float = 3.125
    use_multimodal_rope: bool = False
    # Reference tokens with their token grids: audio [L, C] rows, image [h * w, C] on an (h, w) grid, video
    # [t * h * w, C] on a (t, h, w) grid; and the video slot each audio is the track of, -1 for a standalone one.
    ref_audio_feats: list[torch.Tensor] = field(default_factory=list)
    ref_image_feats: list[torch.Tensor] = field(default_factory=list)
    ref_image_grids: list[tuple[int, int]] = field(default_factory=list)
    ref_video_feats: list[torch.Tensor] = field(default_factory=list)
    ref_video_grids: list[tuple[int, int, int]] = field(default_factory=list)
    ref_audio_video_indices: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.video_token_num = self.video_x_t.shape[0]
        self.origin_audio_feat_len = self.audio_x_t.shape[0]
        self.audio_x_t = self.audio_x_t[: self.audio_feat_len]
        self.txt_feat = self.txt_feat[: self.txt_feat_len]
        if self.per_token_audio_t is not None:
            self.per_token_audio_t = self.per_token_audio_t[: self.audio_feat_len]
        self.video_channel = self.video_x_t.shape[-1]
        self.audio_channel = self.audio_x_t.shape[-1]
        self.ref_feats = [*self.ref_audio_feats, *self.ref_image_feats, *self.ref_video_feats]
        self.ref_token_num = sum(feat.shape[0] for feat in self.ref_feats)

    @property
    def device(self) -> torch.device:
        return self.video_x_t.device

    @property
    def default_dtype(self) -> torch.dtype:
        return self.video_x_t.dtype

    @property
    def add_time_token(self) -> bool:
        return self.diffusion_t is not None

    @property
    def total_token_num(self) -> int:
        main = self.video_token_num + self.audio_feat_len + self.txt_feat_len
        return main + self.ref_token_num + (1 if self.add_time_token else 0)

    @property
    def feat_to_cat(self) -> list[torch.Tensor]:
        tensors = [self.video_x_t, self.audio_x_t, self.txt_feat, *self.ref_feats]
        if self.add_time_token:
            tensors.append(self.diffusion_t.to(device=self.device, dtype=self.default_dtype).reshape(1, 1))
        return tensors

    @property
    def modality_map_seqlens(self) -> tuple[list[int], list[int]]:
        seqlens = [self.video_token_num, self.audio_feat_len, self.txt_feat_len]
        maps = [Modality.VIDEO, Modality.AUDIO, Modality.TEXT]
        seqlens += [feat.shape[0] for feat in self.ref_feats]
        maps += [Modality.AUDIO] * len(self.ref_audio_feats)
        maps += [Modality.VIDEO] * (len(self.ref_image_feats) + len(self.ref_video_feats))
        if self.add_time_token:
            seqlens.append(1)
            maps.append(Modality.TIME)
        return seqlens, maps

    def _default_coords(
        self,
        shape: tuple[int, int, int],
        ref_feat_shape: tuple[int, int, int],
        offset_thw: tuple[int, int, int] = (0, 0, 0),
        time_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return get_coords(
            shape,
            ref_feat_shape,
            offset_thw=offset_thw,
            device=self.device,
            dtype=self.default_dtype,
            time_positions=time_positions,
        )

    def _video_duration_sec(self, latent_t: int) -> float:
        """Seconds ``latent_t`` latent frames span at ``video_fps``."""
        if latent_t <= 0:
            return 0.0
        if self.vae_first_latent_is_image:
            frame_count = 1.0 + max(latent_t - 1, 0) * self.video_latent_stride
        else:
            frame_count = latent_t * self.video_latent_stride
        return frame_count / self.video_fps

    def _audio_duration_sec(self, token_len: int) -> float:
        if token_len <= 0:
            return 0.0
        return token_len / self.audio_latent_fps

    def _main_duration_sec(self, t_steps: int) -> float:
        return max(self._video_duration_sec(t_steps), self._audio_duration_sec(self.audio_feat_len))

    def _video_time_positions(self, latent_t: int, duration_sec: float) -> torch.Tensor:
        if latent_t <= 0:
            return torch.empty(0, device=self.device, dtype=self.default_dtype)
        if self.vae_first_latent_is_image:
            first_frame_sec = 1.0 / self.video_fps
            zero1 = torch.zeros(1, device=self.device, dtype=self.default_dtype)
            if latent_t == 1:
                time_pos = zero1
            else:
                chunk_sec = (duration_sec - first_frame_sec) / (latent_t - 1)
                idx = torch.arange(latent_t - 1, device=self.device, dtype=self.default_dtype)
                time_pos = torch.cat([zero1, first_frame_sec + chunk_sec * (idx + 0.5)])
        else:
            chunk_sec = duration_sec / latent_t
            idx = torch.arange(latent_t, device=self.device, dtype=self.default_dtype)
            time_pos = (idx + 0.5) * chunk_sec
        return time_pos * self.time_pos_fps

    def _audio_time_positions(self, token_len: int, duration_sec: float | None = None) -> torch.Tensor:
        """Token centres over ``duration_sec``, or at ``audio_latent_fps`` when it is None."""
        if token_len <= 0:
            return torch.empty(0, device=self.device, dtype=self.default_dtype)
        idx = torch.arange(token_len, device=self.device, dtype=self.default_dtype)
        if duration_sec is None:
            return (idx + 0.5) / self.audio_latent_fps * self.time_pos_fps
        return (idx + 0.5) * (duration_sec / token_len) * self.time_pos_fps

    def _visual_coords(self, grid: tuple[int, int, int], time_positions: torch.Tensor) -> torch.Tensor:
        t, h, w = grid
        h_ref, w_ref = (32, 32) if self.spatial_rope_interpolation == "inter" else (h, w)
        return self._default_coords(grid, (t, h_ref, w_ref), time_positions=time_positions)

    def _ref_video_coords(self, grid: tuple[int, int, int], start: float) -> torch.Tensor:
        latent_t = grid[0]
        return self._visual_coords(grid, start + self._video_time_positions(latent_t, self._video_duration_sec(latent_t)))

    def _ref_audio_coords(self, length: int, start: float) -> torch.Tensor:
        return self._default_coords((length, 1, 1), (length, 1, 1), time_positions=start + self._audio_time_positions(length))

    @property
    def coords_to_cat(self) -> list[torch.Tensor]:
        """RoPE coords of every chunk of ``feat_to_cat``. Video and audio share one clock over the clip; the references
        follow it on the same clock, each one second after the previous."""
        t, h, w = self.t // self.t_patch_size, self.h // self.patch_size, self.w // self.patch_size
        duration = self._main_duration_sec(t)
        a = self.audio_feat_len
        main = [
            self._visual_coords((t, h, w), self._video_time_positions(t, duration)),
            self._default_coords((a, 1, 1), (a, 1, 1), time_positions=self._audio_time_positions(a, duration)),
            self._default_coords((self.txt_feat_len, 1, 1), (1, 1, 1), offset_thw=(-self.txt_feat_len, 0, 0)),
        ]
        if self.use_multimodal_rope:
            return self._grouped_coords(main, duration)
        gap = self.time_pos_fps
        cursor = duration * self.time_pos_fps + gap
        coords = list(main)
        for feat in self.ref_audio_feats:
            coords.append(self._ref_audio_coords(feat.shape[0], cursor))
            cursor += self._audio_duration_sec(feat.shape[0]) * self.time_pos_fps + gap
        for grid in self.ref_image_grids:
            coords.append(self._visual_coords((1, *grid), torch.tensor([cursor], device=self.device, dtype=self.default_dtype)))
            cursor += gap
        for grid in self.ref_video_grids:
            coords.append(self._ref_video_coords(grid, cursor))
            cursor += self._video_duration_sec(grid[0]) * self.time_pos_fps + gap
        if self.add_time_token:
            coords.append(self._default_coords((1, 1, 1), (1, 1, 1)))
        return coords

    def _reference_slots(self, text_cursor: int, main_duration: float) -> tuple[dict, int]:
        """(text-axis group, start time) of each standalone audio, image and video; a video's audio track shares the
        video's slot, which then lasts as long as the longer of the two."""
        parents = self.ref_audio_video_indices
        if len(parents) != len(self.ref_audio_feats):
            raise ValueError("ref_audio_video_indices must give one video slot (or -1) per reference audio")
        paired = {}
        for audio_index, video_index in enumerate(parents):
            if not -1 <= video_index < len(self.ref_video_grids):
                raise ValueError(f"Reference audio {audio_index} points to a missing video slot {video_index}")
            if video_index >= 0:
                if video_index in paired:
                    raise ValueError(f"Reference video {video_index} has more than one audio track")
                paired[video_index] = audio_index
        entries = [
            (("audio", k), self._audio_duration_sec(self.ref_audio_feats[k].shape[0]))
            for k, parent in enumerate(parents)
            if parent == -1
        ]
        entries += [(("image", k), 0.0) for k in range(len(self.ref_image_grids))]
        for k, grid in enumerate(self.ref_video_grids):
            duration = self._video_duration_sec(grid[0])
            if k in paired:
                duration = max(duration, self._audio_duration_sec(self.ref_audio_feats[paired[k]].shape[0]))
            entries.append((("video", k), duration))
        slots, cursor = {}, (main_duration + 1.0) * self.time_pos_fps
        for key, duration in entries:
            slots[key] = (text_cursor, cursor)
            text_cursor += 1
            cursor += (duration + 1.0) * self.time_pos_fps
        return slots, text_cursor

    def _grouped_coords(self, main: list[torch.Tensor], duration: float) -> list[torch.Tensor]:
        """Multimodal RoPE: each chunk is a group on the text axis (the text tokens one position each, their
        time/h/w zeroed), and every reference slot one more group after the text."""

        def render(value: torch.Tensor, group: int, text: bool = False) -> torch.Tensor:
            n = value.shape[0]
            if text:
                axis = torch.arange(group, group + n, device=self.device, dtype=self.default_dtype)
            else:
                axis = torch.full((n,), group, device=self.device, dtype=self.default_dtype)
            return to_4axis_coords(value, axis, zero_thw=text)

        coords, cursor = [], 0
        for i, value in enumerate(main):
            if value.shape[0]:
                coords.append(render(value, cursor, text=i == 2))
                cursor += value.shape[0] + 1 if i == 2 else 1
        slots, cursor = self._reference_slots(cursor, duration)
        for k, parent in enumerate(self.ref_audio_video_indices):
            group, start = slots[("audio", k) if parent == -1 else ("video", parent)]
            coords.append(render(self._ref_audio_coords(self.ref_audio_feats[k].shape[0], start), group))
        for k, grid in enumerate(self.ref_image_grids):
            group, start = slots[("image", k)]
            times = torch.tensor([start], device=self.device, dtype=self.default_dtype)
            coords.append(render(self._visual_coords((1, *grid), times), group))
        for k, grid in enumerate(self.ref_video_grids):
            group, start = slots[("video", k)]
            coords.append(render(self._ref_video_coords(grid, start), group))
        if self.add_time_token:
            coords.append(render(self._default_coords((1, 1, 1), (1, 1, 1)), cursor))
        return coords

    @property
    def time_token_sequence(self) -> torch.Tensor:
        if self.time_channel_dim == 0:
            return torch.empty(self.total_token_num, 0, device=self.device)
        assert self.per_token_video_t is not None and self.per_token_audio_t is not None
        parts = [
            self.per_token_video_t.squeeze(-1),
            self.per_token_audio_t.squeeze(-1),
            torch.zeros(self.txt_feat_len + self.ref_token_num, device=self.device),
        ]
        if self.add_time_token:
            parts.append(self.diffusion_t.reshape(1).to(self.device))
        raw_t = torch.cat(parts, dim=0)
        if self.time_channel_dim == 1:
            return raw_t.unsqueeze(-1)
        return sinusoidal_embedding_1d(self.time_channel_dim, raw_t)


@dataclass
class SimplePackedData:
    items: list[SingleData]

    def __post_init__(self) -> None:
        if len(self.items) == 0:
            raise ValueError("SimplePackedData must contain at least one item.")
        self._total_token_num_list = [item.total_token_num for item in self.items]
        self._total_token_num_sum = sum(self._total_token_num_list)
        self._total_token_num_max = max(self._total_token_num_list)
        self._total_token_cu_seqlens = _seqlens2cu_seqlens(self._total_token_num_list)

    @property
    def device(self) -> torch.device:
        return self.items[0].device

    @property
    def default_dtype(self) -> torch.dtype:
        return self.items[0].default_dtype

    def build_token_sequence(self, row_range: tuple[int, int] | None = None) -> torch.Tensor:
        feat_to_cat = list(chain.from_iterable(item.feat_to_cat for item in self.items))
        return _pad_cat(feat_to_cat, self.device, self.default_dtype, row_range)

    @property
    def modality_mapping(self) -> torch.Tensor:
        seqlens: list[int] = []
        maps: list[int] = []
        for item in self.items:
            item_seqlens, item_maps = item.modality_map_seqlens
            seqlens.extend(item_seqlens)
            maps.extend(item_maps)
        return _segment_paint(maps, seqlens, dtype=torch.int32, device=self.device, output_size=self.total_token_num)

    @property
    def coords_mapping(self) -> torch.Tensor:
        coords = list(chain.from_iterable(item.coords_to_cat for item in self.items))
        return torch.cat(coords, dim=0)

    @property
    def time_token_sequence(self) -> torch.Tensor:
        return torch.cat([item.time_token_sequence for item in self.items], dim=0)

    @property
    def total_token_num(self) -> int:
        return self._total_token_num_sum

    @property
    def cu_seqlen(self) -> torch.Tensor:
        return self._total_token_cu_seqlens.clone()

    @property
    def max_seqlen(self) -> int:
        return self._total_token_num_max

    def __getitem__(self, index: int) -> SingleData:
        return self.items[index]

    def depack_token_sequence(self, token_sequence: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        videos, audios = [], []
        for item, token_slice in zip(self.items, torch.split(token_sequence, self._total_token_num_list, dim=0)):
            video_flat = token_slice[: item.video_token_num, : item.video_channel]
            c_out = item.video_channel // (item.t_patch_size * item.patch_size * item.patch_size)
            video = rearrange(
                video_flat,
                "(T H W) (pT pH pW C) -> C (T pT) (H pH) (W pW)",
                T=item.t // item.t_patch_size,
                H=item.h // item.patch_size,
                W=item.w // item.patch_size,
                pT=item.t_patch_size,
                pH=item.patch_size,
                pW=item.patch_size,
                C=c_out,
            ).contiguous()
            audio = torch.zeros(
                item.origin_audio_feat_len, item.audio_channel, device=token_sequence.device, dtype=token_sequence.dtype
            )
            audio[: item.audio_feat_len] = token_slice[
                item.video_token_num : item.video_token_num + item.audio_feat_len, : item.audio_channel
            ]
            videos.append(video)
            audios.append(audio)
        return torch.stack(videos, dim=0), torch.stack(audios, dim=0)


def build_token_rows(packed: SimplePackedData, rows: torch.Tensor) -> torch.Tensor:
    """``cat(feat_to_cat)[rows]`` with channels zero-padded to the widest, without building the whole sequence;
    rows past the tokens (EP/CP alignment padding) stay zero."""
    feats = list(chain.from_iterable(item.feat_to_cat for item in packed.items))
    out = torch.zeros(rows.shape[0], max(t.shape[-1] for t in feats), device=packed.device, dtype=packed.default_dtype)
    offset = 0
    for tensor in feats:
        picked = ((rows >= offset) & (rows < offset + tensor.shape[0])).nonzero().squeeze(1)
        if picked.numel():
            # A feature may sit on another device than the pack: only its picked rows move.
            picked_rows = tensor.index_select(0, (rows[picked] - offset).to(tensor.device))
            out[picked, : tensor.shape[-1]] = picked_rows.to(device=out.device, dtype=out.dtype)
        offset += tensor.shape[0]
    return out


class Magi2DataProxy:
    single_data_cls = SingleData

    def __init__(self, config: DataProxyConfig) -> None:
        self.config = config
        self.patch_size = config.patch_size
        self.t_patch_size = config.t_patch_size
        self._saved_data: dict[str, Any] = {}
        # Packed shape -> layout, least recently used first.
        self._window_dsa_layouts: dict[tuple, PackedWindowDSALayout] = {}

    def saved_for_output(self, **kwargs: Any) -> None:
        self._saved_data.update(kwargs)

    def get_saved_data(self, key: str) -> Any:
        return self._saved_data[key]

    def model_kwargs(self) -> dict[str, Any]:
        """The keyword arguments the model takes with the last :meth:`process_input`'s rows."""
        return self.get_saved_data("model_kwargs")

    def _reduce_max_token_num_for_ep_cp(self, total_token_num: int) -> int:
        if not (dist.is_available() and dist.is_initialized()):
            return total_token_num

        device = PLATFORM.device() if PLATFORM.is_available() else torch.device("cpu")
        total = torch.tensor([total_token_num], device=device, dtype=torch.int64)
        max_sizes = [total]

        ep_size = psm.get_world_size("ep")
        if ep_size > 1:
            max_size_in_ep = total.clone()
            dist.all_reduce(max_size_in_ep, op=dist.ReduceOp.MAX, group=psm.get_parallel_group("ep"))
            max_sizes.append(max_size_in_ep)

        cp_size = psm.get_world_size("cp")
        if cp_size > 1:
            max_size_in_cp = total.clone()
            dist.all_reduce(max_size_in_cp, op=dist.ReduceOp.MAX, group=psm.get_parallel_group("cp"))
            max_sizes.append(max_size_in_cp)

        return max(int(max_size.item()) for max_size in max_sizes)

    def _pad_for_ep_cp(
        self,
        total_token_num: int,
        coords_mapping: torch.Tensor,
        modality_mapping: torch.Tensor,
        time_token_sequence: torch.Tensor,
        varlen_handler: VarlenHandler,
    ):
        """Pad the per-token metadata to the length every rank of the EP/CP group shares, the group's longest
        sequence rounded up by :func:`ep_cp_padded_len`, and return it with ``pad_size``, the rows added.

        The padding rows form one extra varlen segment (placeholder coords, TEXT modality, zero time tokens), so
        real tokens never attend to them, and ``process_output`` drops them. The token sequence is not padded here:
        ``process_input`` builds it with the ``pad_size`` zero rows in place, only this rank's rows under CP, so the
        full fp32 sequence is never built twice.
        """
        cp_size = max(1, psm.get_world_size("cp"))
        ep_size = max(1, psm.get_world_size("ep"))
        if cp_size <= 1 and ep_size <= 1:
            return coords_mapping, modality_mapping, time_token_sequence, varlen_handler, 0

        target_size = self._reduce_max_token_num_for_ep_cp(total_token_num)
        padded_size = ep_cp_padded_len(target_size)
        pad_size = padded_size - total_token_num

        device = coords_mapping.device
        pad_coords = get_coords(
            shape=(pad_size, 1, 1), ref_feat_shape=(pad_size, 1, 1), offset_thw=(0, 0, 0), device=device, dtype=torch.float32
        )
        if coords_mapping.shape[-1] == 10:
            pad_coords = to_4axis_coords(pad_coords, torch.zeros(pad_size, device=device, dtype=torch.float32), zero_thw=True)
        coords_mapping = torch.cat([coords_mapping, pad_coords], dim=0)
        modality_mapping = F.pad(modality_mapping, (0, pad_size), value=int(Modality.TEXT))
        if time_token_sequence.shape[-1] == 0:
            time_token_sequence = time_token_sequence.new_zeros(padded_size, 0)
        else:
            time_token_sequence = F.pad(time_token_sequence, (0, 0, 0, pad_size), value=0)
        varlen_handler = VarlenHandler(
            cu_seqlens_q=torch.cat(
                [varlen_handler.cu_seqlens_q, torch.tensor([padded_size], device=device, dtype=torch.int32)]
            ),
            cu_seqlens_k=torch.cat(
                [varlen_handler.cu_seqlens_k, torch.tensor([padded_size], device=device, dtype=torch.int32)]
            ),
            max_seqlen_q=max(varlen_handler.max_seqlen_q, pad_size),
            max_seqlen_k=max(varlen_handler.max_seqlen_k, pad_size),
        )
        return coords_mapping, modality_mapping, time_token_sequence, varlen_handler, pad_size

    def img2tokens(self, x_t: torch.Tensor) -> torch.Tensor:
        kernel_size = (self.t_patch_size, self.patch_size, self.patch_size)
        if not all(s >= k for s, k in zip(x_t.shape[2:], kernel_size)):
            return torch.empty(x_t.shape[0], 0, x_t.shape[1] * math.prod(kernel_size), device=x_t.device, dtype=x_t.dtype)
        # Non-overlapping patches by reshape, laid out as UnfoldNd lays them (channel, then kernel offset): its one-hot
        # conv3d rounds FP32 on S5000, whose muDNN convolutions truncate to TF32's 10-bit mantissa by default.
        n, c = x_t.shape[:2]
        (kt, kh, kw), (t, h, w) = kernel_size, (s // k for s, k in zip(x_t.shape[2:], kernel_size))
        x_t = x_t[:, :, : t * kt, : h * kh, : w * kw].reshape(n, c, t, kt, h, kh, w, kw)
        return x_t.permute(0, 2, 4, 6, 1, 3, 5, 7).reshape(n, t * h * w, c * kt * kh * kw).contiguous()

    def process_input(
        self, data: ModelInput, cp_shard: tuple[int, int] | None = None, window_dsa_dense: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, VarlenHandler, torch.Tensor]:
        # window_dsa_dense: one of a sparse base's leading dense steps (WindowDSAConfig.dense_steps).
        batch_size, input_video_channel, t, h, w = data.x_t.shape
        video_tokens = self.img2tokens(data.x_t)
        audio_tokens = data.audio_x_t.contiguous()
        text_tokens = data.txt_feat.contiguous()

        ptv_tokens = None
        pta = None
        if self.config.time_channel_dim > 0 and data.per_token_video_t is not None:
            ptv_tokens = self.img2tokens(data.per_token_video_t)[:, :, :1]
            pta = data.per_token_audio_t

        kernel = (self.t_patch_size, self.patch_size, self.patch_size)
        refs = dict(
            ref_audio_feats=list(data.ref_audio_feats),
            ref_image_feats=[self.img2tokens(feat)[0] for feat in data.ref_image_feats],
            ref_image_grids=[(feat.shape[3] // kernel[1], feat.shape[4] // kernel[2]) for feat in data.ref_image_feats],
            ref_video_feats=[self.img2tokens(feat)[0] for feat in data.ref_video_feats],
            ref_video_grids=[tuple(s // k for s, k in zip(feat.shape[2:], kernel)) for feat in data.ref_video_feats],
            ref_audio_video_indices=list(data.ref_audio_video_indices),
        )
        items = [
            self.single_data_cls(
                video_x_t=video_tokens[i],
                audio_x_t=audio_tokens[i],
                audio_feat_len=_to_int(data.audio_feat_len[i]),
                txt_feat=text_tokens[i],
                txt_feat_len=_to_int(data.txt_feat_len[i]),
                t=t,
                h=h,
                w=w,
                patch_size=self.patch_size,
                t_patch_size=self.t_patch_size,
                spatial_rope_interpolation=self.config.spatial_rope_interpolation,
                diffusion_t=data.t[i] if self.config.add_time_token else None,
                per_token_video_t=ptv_tokens[i] if ptv_tokens is not None else None,
                per_token_audio_t=pta[i] if pta is not None else None,
                time_channel_dim=self.config.time_channel_dim,
                audio_latent_fps=self.config.audio_latent_fps,
                time_pos_fps=self.config.time_pos_fps,
                vae_first_latent_is_image=self.config.vae_first_latent_is_image,
                video_fps=self.config.video_fps,
                video_latent_stride=self.config.video_latent_stride,
                use_multimodal_rope=self.config.use_multimodal_rope,
                **refs,
                **self._single_data_fields(data, i),
            )
            for i in range(batch_size)
        ]

        packed = SimplePackedData(items)
        varlen_handler = VarlenHandler(
            cu_seqlens_q=packed.cu_seqlen.to(device=data.x_t.device, dtype=torch.int32),
            cu_seqlens_k=packed.cu_seqlen.to(device=data.x_t.device, dtype=torch.int32),
            max_seqlen_q=packed.max_seqlen,
            max_seqlen_k=packed.max_seqlen,
        )
        coords_mapping, modality_mapping, time_token_sequence, varlen_handler, pad_size = self._pad_for_ep_cp(
            packed.total_token_num, packed.coords_mapping, packed.modality_mapping, packed.time_token_sequence, varlen_handler
        )

        # The padded (N, 5120) fp32 sequence is built once, alignment rows included. cp_shard=(rank, size) builds
        # only that rank's Ulysses rows, as the SR proxy does.
        row_range = (0, packed.total_token_num + pad_size)
        if cp_shard is not None:
            split_sizes = even_split_sizes(row_range[1], cp_shard[1])
            row_range = (sum(split_sizes[: cp_shard[0]]), sum(split_sizes[: cp_shard[0] + 1]))
        padded_token_num = packed.total_token_num + pad_size
        if self.config.window_dsa is None:
            order, model_kwargs = None, {}
        elif window_dsa_dense:
            # Rows stay in pack order: a dense plan attends each sample whole, as a dense base does.
            order = None
            layout = self._packed_window_dsa_layout(packed, padded_token_num, packed.device, dense=True)
            model_kwargs = {"window_dsa_key": layout.key}
        else:
            # Window_dsa runs on the rows in its dispatch order, a permutation inside each varlen segment.
            layout = self._window_dsa_layout(packed, padded_token_num)
            order, model_kwargs = layout.token_order, self._window_dsa_model_kwargs(packed, pad_size, layout)
        token_sequence = (
            packed.build_token_sequence(row_range)
            if order is None
            else build_token_rows(packed, order[row_range[0] : row_range[1]])
        )

        self.saved_for_output(
            simple_packed_data=packed,
            input_video_channel=input_video_channel,
            pad_size=pad_size,
            token_order=order,
            model_kwargs=model_kwargs,
        )
        if order is not None:
            coords_mapping, modality_mapping, time_token_sequence = (
                t.index_select(0, order) for t in (coords_mapping, modality_mapping, time_token_sequence)
            )
        return (token_sequence, coords_mapping, modality_mapping, varlen_handler, time_token_sequence)

    def _single_data_fields(self, data: ModelInput, index: int) -> dict[str, Any]:
        """Extra ``single_data_cls`` fields of sample ``index``."""
        return {}

    def _window_dsa_layout(self, packed: SimplePackedData, padded_token_num: int) -> PackedWindowDSALayout | WindowDSALayout:
        """Dispatch order and plans of the pack padded to ``padded_token_num`` rows; every denoising step of a request
        packs the same shape and reuses them."""
        return self._packed_window_dsa_layout(packed, padded_token_num, packed.device)

    def _packed_window_dsa_layout(
        self, packed: SimplePackedData, padded_token_num: int, device: torch.device, dense: bool = False
    ) -> PackedWindowDSALayout:
        samples = []
        for item, token_num in zip(packed.items, packed._total_token_num_list):
            grid = (item.t // item.t_patch_size, item.h // item.patch_size, item.w // item.patch_size)
            if math.prod(grid) != item.video_token_num:
                raise ValueError(f"window_dsa: video grid {grid} vs {item.video_token_num} video tokens")
            samples.append((grid, token_num))
        signature = (tuple(samples), padded_token_num, device, dense)
        layout = self._window_dsa_layouts.pop(signature, None)
        if layout is None:
            layout = build_packed_window_dsa_layout(
                self.config.window_dsa, samples=samples, total_token_num=padded_token_num, device=device, dense=dense
            )
        self._window_dsa_layouts[signature] = layout
        if len(self._window_dsa_layouts) > _WINDOW_DSA_LAYOUTS:
            del self._window_dsa_layouts[next(iter(self._window_dsa_layouts))]
        return layout

    def _window_dsa_model_kwargs(
        self, packed: SimplePackedData, pad_size: int, layout: PackedWindowDSALayout | WindowDSALayout
    ) -> dict[str, Any]:
        """What the model takes with the rows in ``layout``'s dispatch order."""
        return {"window_dsa_key": layout.key}

    def process_output(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        order = self.get_saved_data("token_order")
        if order is not None:
            x = torch.empty_like(x).index_copy_(0, order, x)
        packed: SimplePackedData = self.get_saved_data("simple_packed_data")
        pad_size = self.get_saved_data("pad_size")
        if pad_size > 0:
            x = x[:-pad_size]
        x_video, x_audio = packed.depack_token_sequence(x)
        return x_video, x_audio
