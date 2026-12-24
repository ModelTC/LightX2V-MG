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

"""magi2's VAEs, reusing the MAGI-2 implementations under ``inference/``: the Wan2.2 VAE encodes an image-to-video
first frame and the reference images / videos, and the EAR VAE encodes the reference audios and decodes the audio, on
rank 0; TurboVAE decodes the video on every rank, each rank a contiguous share of its time windows."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
from diffusers.video_processor import VideoProcessor
from PIL import Image

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.common.offload_utils import OffloadMode, OffloadUtils
from lightx2v.models.networks.magi2_s5000.model.turbo_vae import get_turbo_vaed
from lightx2v.models.networks.magi2_s5000.model.wan_vae import get_vae2_2
from lightx2v.models.networks.magi2_s5000.model.ear_audio import EARAudioFeatureExtractor

WAN_VAE_FILE = "Wan2.2_VAE.pth"
ROUNDTRIP = OffloadMode.ROUNDTRIP


def resizecrop(image: Image.Image, height: int, width: int) -> Image.Image:
    """The center crop of ``image`` at the ``height : width`` aspect ratio."""
    w, h = image.size
    if (w, h) == (width, height):
        return image
    if h / w > height / width:
        new_w, new_h = w, int(w * height / width)
    else:
        new_w, new_h = int(h * width / height), h
    left, top = (w - new_w) / 2, (h - new_h) / 2
    return image.crop((left, top, left + new_w, top + new_h))


def _to_uint8(window: torch.Tensor) -> torch.Tensor:
    """[T, H, W, C] uint8 frames of a decoded [C, T, H, W] window in [-1, 1]."""
    frames = [chunk.float().mul(0.5).add(0.5).clamp(0, 1).mul(255).to(torch.uint8) for chunk in window.split(16, dim=1)]
    return torch.cat(frames, dim=1).permute(1, 2, 3, 0)


class Magi2Vae:
    def __init__(self, ec, encoder_ranks: tuple[int, ...] = (0,)):
        """``encoder_ranks`` hold the Wan and audio VAE encoders (rank 0 also decodes the audio)."""
        self.device = str(PLATFORM.device())
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.stride = ec.vae_stride[1]
        # Built on the device: the MUSA TurboVAE kernels take the weights it lays out there.
        self.turbo_vae = get_turbo_vaed(ec.student_config, ec.student_ckpt, self.device, weight_dtype=torch.bfloat16)
        OffloadUtils.setup(self.turbo_vae, ROUNDTRIP, self.device)
        if self.rank in encoder_ranks:
            self.wan_vae = get_vae2_2(os.path.join(ec.model_path, WAN_VAE_FILE), "cpu", weight_dtype=torch.float32)
            self.audio_vae = EARAudioFeatureExtractor(ec.audio_vae_model_path)
            for model in (self.wan_vae, self.audio_vae.vae_model):
                OffloadUtils.setup(model, ROUNDTRIP, self.device)
            self.video_processor = VideoProcessor(vae_scale_factor=ec.vae_stride[1])
            self.sample_rate = self.audio_vae.sample_rate

    @torch.inference_mode()
    def encode_image(self, image: Image.Image, height: int, width: int) -> torch.Tensor:
        """The [1, C, 1, h, w] latent of the first frame, cropped and resized to ``height x width`` (an encoder rank)."""
        image = self.video_processor.preprocess(resizecrop(image, height, width), height=height, width=width)
        image = image.to(device=self.device, dtype=torch.bfloat16).unsqueeze(2)[:, :3]
        with OffloadUtils.on_device(self.wan_vae, ROUNDTRIP, self.device):
            return self.wan_vae.encode(image.float())

    @torch.inference_mode()
    def encode_frames(self, frames: np.ndarray) -> torch.Tensor:
        """The [1, C, t, h, w] latent of [T, H, W, 3] uint8 frames (an encoder rank)."""
        video = torch.from_numpy(frames).permute(3, 0, 1, 2).unsqueeze(0)
        video = video.to(device=self.device, dtype=torch.float32).div_(127.5).sub_(1)
        with OffloadUtils.on_device(self.wan_vae, ROUNDTRIP, self.device):
            return self.wan_vae.encode(video)

    @torch.inference_mode()
    def encode_audio(self, waveform: np.ndarray) -> torch.Tensor:
        """The [1, L, 64] latent of a [2, samples] 44.1 kHz waveform (an encoder rank)."""
        ear = self.audio_vae
        with OffloadUtils.on_device(ear.vae_model, ROUNDTRIP, self.device):
            latent = ear.vae_model.encode(torch.from_numpy(waveform).to(self.device)[None], use_sample=False)
        return ((latent - ear.rescale_mean) / ear.rescale_std).permute(0, 2, 1)

    @torch.inference_mode()
    def decode_video(self, latent: torch.Tensor, tail_frames: int = 0) -> Optional[np.ndarray]:
        """[T + tail_frames, H, W, C] uint8 frames of a [1, C, T, h, w] latent, ending in ``tail_frames`` more copies
        of the last frame, on rank 0; None on the other ranks. Every rank calls it: each decodes its windows, and
        rank 0 gathers them, padded to the longest share. The frames reach the host in one copy: a fresh host
        allocation of a 1080p clip costs seconds once the offloaded weights have fragmented host memory."""
        latent = latent.to(device=self.device, dtype=torch.bfloat16)
        with OffloadUtils.on_device(self.turbo_vae, ROUNDTRIP, self.device):
            windows = [_to_uint8(w[0]) for w in self.turbo_vae.iter_decode(latent, self.rank, self.world)]
        local = torch.cat(windows) if windows else None
        del windows
        counts = torch.zeros(self.world, dtype=torch.int64, device=self.device)
        dist.all_gather_into_tensor(counts, torch.tensor([0 if local is None else local.shape[0]], device=self.device))
        counts = counts.tolist()
        height, width = latent.shape[3] * self.stride, latent.shape[4] * self.stride
        padded = torch.zeros((max(counts), height, width, 3), dtype=torch.uint8, device=self.device)
        if local is not None:
            padded[: local.shape[0]] = local
        del local
        gathered = torch.empty((self.world, *padded.shape), dtype=torch.uint8, device=self.device)
        dist.all_gather_into_tensor(gathered, padded)
        del padded
        if self.rank != 0:
            return None
        frames = [gathered[r, :n] for r, n in enumerate(counts) if n]
        frames += [frames[-1][-1:]] * tail_frames
        return torch.cat(frames).cpu().numpy()

    @torch.inference_mode()
    def decode_audio(self, audio_latent: torch.Tensor) -> np.ndarray:
        """[samples, channels] waveform of a [1, L, 64] audio latent (rank 0)."""
        with OffloadUtils.on_device(self.audio_vae.vae_model, ROUNDTRIP, self.device):
            waveform = self.audio_vae.decode(audio_latent[0].to(self.device).T)
        return waveform.squeeze(0).T.cpu().numpy()
