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

"""The MAGI-2 MoE super-resolution model.

A magi2-architecture MoE with window_dsa attention. It samples the 1080p latent from pure noise with UniPC, one
conditional forward a step: the 12.5 fps base latent is its own clean token stream (the LR condition), the request's
reference images and videos follow it as clean streams, and the text is only the fps-mode tag. The double-fps SR
outputs ``2 T - 1`` latent frames (25 fps) for a base latent of ``T``.
"""

from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
from typing import Iterator, Optional, Union

import numpy as np
import torch
import torch.distributed as dist
from diffusers.schedulers.scheduling_utils import SchedulerOutput

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.common.inference_prep import prepare_for_inference
from lightx2v.models.networks.magi2_s5000.config import Magi2Config
from lightx2v.models.networks.magi2_s5000.model.magi2 import build_moe_sr
from lightx2v.models.networks.magi2_s5000.common.offload_utils import OffloadMode, OffloadUtils
from lightx2v.models.networks.magi2_s5000.distributed import psm
from lightx2v.models.networks.magi2_s5000.common import print_mem_info_rank_0, print_rank_0
from lightx2v.models.networks.magi2_s5000.common.timer import StepTimer

from lightx2v.models.networks.magi2_s5000.pipeline.unipc import FlowUniPCMultistepScheduler
from .moe_sr_data_proxy import MoeSrDataProxy, MoeSrModelInput
from lightx2v.models.networks.magi2_s5000.distributed.row_groups import head_row_groups
from lightx2v.models.networks.magi2_s5000.model.magi2.modeling import set_attention_row_groups
from lightx2v.models.networks.magi2_s5000.distributed.simple_fsdp.builder import drop_persistent
from .base import _maybe_profile

# Base latent frames to SR latent frames: the double-fps SR's 2 T - 1.
LR_TIME_SCALE = 2
# The most base latent frames one SR pass was trained on: 125 frames, 10 s at 12.5 fps.
MAX_LR_LATENTS = 94


def load_fps_tag(path: str, channels: int) -> torch.Tensor:
    """[n, channels] fp32 text features of the double-fps tag (pre-encoded with the caption text encoder)."""
    tags = torch.load(path, map_location="cpu", weights_only=True)
    tag = tags.get("double") if isinstance(tags, dict) else None
    if not isinstance(tag, torch.Tensor) or tag.ndim != 2 or tag.shape[1] != channels:
        raise ValueError(f"{path} has no [n, {channels}] fps tag feature 'double'")
    return tag.float()


class MoeSrUniPCScheduler(FlowUniPCMultistepScheduler):
    """UniPC as the MoE SR was distilled with: sigmas from exactly 1 and float timesteps (1000 and 833.33 for 2 steps
    at shift 5, where the stock schedule truncates to 999 and 833), and the pure-noise step by Euler, as UniPC's
    lambda is singular at sigma 1. At the stock timesteps some noises fog the output blue."""

    def set_timesteps(
        self, num_inference_steps: int, device: Union[str, torch.device, None] = None, shift: Optional[float] = None
    ) -> None:
        sigmas = np.linspace(1.0, self.sigma_min, num_inference_steps + 1)[:-1]
        super().set_timesteps(num_inference_steps, device=device, sigmas=sigmas, shift=shift)
        shift = self.config.shift if shift is None else shift
        shifted = shift * sigmas / (1 + (shift - 1) * sigmas)
        self.timesteps = torch.from_numpy((shifted * self.config.num_train_timesteps).astype(np.float32)).to(device)

    def step(
        self,
        model_output: torch.Tensor,
        timestep: Union[int, torch.Tensor],
        sample: torch.Tensor,
        return_dict: bool = True,
        generator: Optional[torch.Generator] = None,
    ) -> Union[SchedulerOutput, tuple[torch.Tensor]]:
        if self.step_index is None:
            self._init_step_index(timestep)
        if self.step_index != 0 or self.sigmas[0].item() != 1.0:
            return super().step(model_output, timestep, sample, return_dict=return_dict, generator=generator)
        sigma, sigma_next = (s.to(device=sample.device, dtype=torch.float32) for s in self.sigmas[:2])
        prev_sample = (sample.float() + (sigma_next - sigma) * model_output.float()).to(sample.dtype)
        self.this_order = 1
        self.last_sample = None
        self._step_index += 1
        return (prev_sample,) if not return_dict else SchedulerOutput(prev_sample=prev_sample)


@contextmanager
def multistep_state_on_host(scheduler: FlowUniPCMultistepScheduler) -> Iterator[None]:
    """The UniPC history (full fp32 SR latents) on the host while the model runs, to leave its peak the room."""
    if scheduler.last_sample is None:
        yield
        return
    device = scheduler.last_sample.device
    scheduler.model_outputs = [None if o is None else o.cpu() for o in scheduler.model_outputs]
    scheduler.last_sample = scheduler.last_sample.cpu()
    try:
        yield
    finally:
        scheduler.model_outputs = [None if o is None else o.to(device) for o in scheduler.model_outputs]
        scheduler.last_sample = scheduler.last_sample.to(device)


class Magi2MoeSr:
    def __init__(self, config: Magi2Config):
        ec = config.evaluation_config
        self.config = ec
        self.device = str(PLATFORM.device())
        engine_config = deepcopy(config.engine_config)
        engine_config.load = ec.sr_model_path
        if ec.sr_safetensor_save_dir is not None:
            engine_config.safetensor_save_dir = ec.sr_safetensor_save_dir
        # Every rank holds its experts (EP over all ranks) and a whole copy of the dense weights.
        engine_config.enable_simple_fsdp = False
        with psm.mesh_scope("ep-edp", [engine_config.ep_size, -1]):
            self.model = build_moe_sr(config.sr_moe_arch_config, engine_config, move_to_device=False)
            # CP over several nodes: heads that do not divide by the CP also split their query rows across nodes.
            set_attention_row_groups(config.sr_moe_arch_config.num_heads_q, head_row_groups(config.sr_moe_arch_config.num_heads_q))
        arch = config.sr_moe_arch_config
        prepare_for_inference(self.model, OffloadMode.ROUNDTRIP)
        OffloadUtils.setup(self.model, OffloadMode.ROUNDTRIP, self.device)
        self.data_proxy = MoeSrDataProxy(ec.sr_moe_data_proxy_config)
        self.fps_tag = load_fps_tag(ec.sr_fps_tag_path, arch.text_in_channels).to(self.device)
        self.latent_channels = arch.video_in_channels
        self.audio_channels = arch.audio_in_channels
        print_mem_info_rank_0("[magi2 sr] ready")

    def _model_input(self, latent: torch.Tensor, t: torch.Tensor, lr_latent: torch.Tensor, references: dict) -> MoeSrModelInput:
        """One step's input: every target token at diffusion time ``t`` (in [0, 1]), the LR condition at 0."""
        dev = latent.device
        return MoeSrModelInput(
            x_t=latent,
            audio_x_t=torch.zeros(1, 0, self.audio_channels, device=dev),
            audio_feat_len=torch.zeros(1, dtype=torch.long, device=dev),
            txt_feat=self.fps_tag.unsqueeze(0),
            txt_feat_len=torch.tensor([self.fps_tag.shape[0]], device=dev),
            t=t.reshape(1),
            per_token_video_t=t.reshape(1, 1, 1, 1, 1).expand(1, 1, *latent.shape[2:]).clone(),
            per_token_audio_t=torch.zeros(1, 0, 1, device=dev),
            lr_cond_feat=lr_latent,
            lr_time_scale=LR_TIME_SCALE,
            **references,
        )

    def _forward(self, model_input: MoeSrModelInput) -> torch.Tensor:
        cp_shard = (dist.get_rank(psm.get_parallel_group("cp")), psm.get_world_size("cp"))
        x, *proxy_inputs = self.data_proxy.process_input(model_input, cp_shard=cp_shard)
        output = self.model(x, *proxy_inputs, x_dispatched=True, **self.data_proxy.model_kwargs())
        video, _ = self.data_proxy.process_output(output)
        return video

    @torch.inference_mode()
    def upscale(
        self, lr_latent: torch.Tensor, sr_height: int, sr_width: int, steps: int, references: Optional[dict] = None
    ) -> torch.Tensor:
        """The SR latent [1, C, 2 T - 1, H, W] of a base latent [1, C, T, h, w]; ``references`` are the reference
        images and videos as :class:`MoeSrModelInput` ``ref_*`` fields."""
        if lr_latent.shape[2] > MAX_LR_LATENTS:
            raise ValueError(f"the MoE SR takes at most {MAX_LR_LATENTS} base latent frames (30 s) in one pass")
        lr_latent = lr_latent.to(device=self.device, dtype=torch.float32)
        stride, patch = self.config.sr_vae_stride, self.config.sr_patch_size
        target_h = sr_height // stride[1] // patch[1] * patch[1]
        target_w = sr_width // stride[2] // patch[2] * patch[2]
        target_t = LR_TIME_SCALE * (lr_latent.shape[2] - 1) + 1
        generator = torch.Generator(device="cpu").manual_seed(self.config.sr_seed)
        shape = (1, self.latent_channels, target_t, target_h, target_w)
        latent = torch.randn(shape, dtype=torch.float32, device="cpu", generator=generator).to(self.device)
        scheduler = MoeSrUniPCScheduler()
        shift = self.config.shift if self.config.sr_shift is None else self.config.sr_shift
        scheduler.set_timesteps(steps, device=self.device, shift=shift)
        with OffloadUtils.on_device(self.model, OffloadMode.ROUNDTRIP, self.device):
            timer = StepTimer("sr denoise", len(scheduler.timesteps))
            for i, t in enumerate(scheduler.timesteps, start=1):
                t_unit = (t.to(device=self.device, dtype=torch.float32) / 1000.0).reshape(1)
                with multistep_state_on_host(scheduler), _maybe_profile(i - 1, len(scheduler.timesteps), "sr"):
                    velocity = self._forward(self._model_input(latent, t_unit, lr_latent, references or {})).float()
                latent = scheduler.step(velocity, t, latent, return_dict=False)[0].float()
                del velocity
                timer.step(i)
            drop_persistent()
        print_rank_0(f"[magi2 sr] {tuple(lr_latent.shape)} -> {tuple(latent.shape)}")
        return latent
