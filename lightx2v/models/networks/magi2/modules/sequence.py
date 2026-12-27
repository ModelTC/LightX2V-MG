# SPDX-License-Identifier: Apache-2.0
"""Static per-rank inputs for the module DiT."""

import torch
import torch.distributed as dist

from ..magi2_packing import Magi2OfficialSequence, Magi2References, sinusoidal_embedding_1d_scaled
from .layers import Magi2FourierRope


class ForwardContext:
    """A rank's stable modality order for grouped projections and inverse order for attention."""

    def __init__(self, modality: torch.Tensor, valid: int, local_rows):
        self.modality = modality
        groups = [local_rows[i] for i in range(3)]
        self.perm = torch.cat(groups)
        self.inv_perm = torch.argsort(self.perm)
        self.sizes = [len(rows) for rows in groups]
        self.valid = valid


class Magi2Sequence(Magi2OfficialSequence):
    def __init__(self, grid, audio_len, cond, model, scheduler):
        group = model.sp_group
        refs = Magi2References(audios=cond["ref_audios"], images=cond["ref_images"], videos=cond["ref_videos"], audio_parents=cond["audio_parents"])
        super().__init__(
            grid=grid,
            audio_len=audio_len,
            text=cond["text"],
            refs=refs,
            device=model.device,
            sp_size=dist.get_world_size(group) if group is not None else 1,
            sp_rank=dist.get_rank(group) if group is not None else 0,
            audio_latent_fps=43.066,  # The official data proxy uses this rounded rate for positions.
        )
        self.ctx = ForwardContext(self.local_modality, self.valid, self.local_rows)
        self.rope = Magi2FourierRope(model.arch_config.rope_bands).to(model.device)(self.local_coords)

        # Each step has just two nonzero diffusion times, shared by all rows of a modality.
        times = torch.stack((scheduler.video_ts, scheduler.audio_ts)).to(model.device)
        self.embed = sinusoidal_embedding_1d_scaled(self.time_channel_dim, times.flatten()).view(2, times.size(1), -1)
        self.features = torch.zeros_like(self.local_static_x)
        self.features[: self._valid_local_end] = self.embed[0, -1]
        self.video_start = max(0, self.hw - self.local_start) if scheduler.first_frame_tokens is not None else 0

    def prepare_step(self, scheduler, step):
        self.copy_step_latents(self.local_static_x, scheduler.video_latents, scheduler.audio_latents)
        if self._v_dst_hi > self.video_start:
            self.features[self.video_start : self._v_dst_hi] = self.embed[0, step]
        if self._a_dst_hi > self._a_dst_lo:
            self.features[self._a_dst_lo : self._a_dst_hi] = self.embed[1, step]
