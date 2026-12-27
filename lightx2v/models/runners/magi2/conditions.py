# SPDX-License-Identifier: Apache-2.0
"""Rank-zero FP32 Wan conditioning and windowed MAGI-2 decoding."""

from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image

from lightx2v.common.offload.module_adapter import temporary_device_weights
from lightx2v.models.audio_encoders.hf.magi2 import load_magi2_ear_vae
from lightx2v.models.networks.magi2.magi2_packing import tail_frames
from lightx2v.models.video_encoders.hf.magi2 import load_magi2_turbo_vae
from lightx2v.models.video_encoders.hf.magi2.base_vae import decode_turbo, load_base_wan_vae, video_pixels
from lightx2v.models.video_encoders.hf.magi2.turbo_vae import resizecrop


class Magi2Conditions:
    def __init__(self, config: dict, device: torch.device):
        self.device = device
        self.offload = config["vae_cpu_offload"]
        self.wan = load_base_wan_vae(config["video_vae_ckpt"], device, self.offload)
        self.turbo = None
        if config["use_turbo_vae"]:
            self.turbo = load_magi2_turbo_vae(component_path=config["turbo_vae_ckpt"], device=device, cpu_offload=self.offload)
        if config["use_compile"]:
            self.wan.compile_encoder()
            if self.turbo is None:
                self.wan.compile_decoder()
        self.audio = load_magi2_ear_vae(
            model_dir=config["audio_vae_ckpt"],
            stats_path=config["audio_latent_stats_path"],
            device=device,
            cpu_offload=self.offload,
        )
        self.sample_rate = self.audio.sample_rate

    @contextmanager
    def _active_wan(self, *modules):
        with temporary_device_weights(*modules, device=self.device, enabled=self.offload):
            try:
                yield
            finally:
                self.wan.reset_decode_state()

    def _encode_video(self, frames, *, first_frame=False):
        # Normalize on CPU. Device division can change the FP32 reference latents.
        pixels = torch.from_numpy(frames).permute(3, 0, 1, 2)[None].float().div_(127.5).sub_(1)
        if first_frame:
            pixels = pixels.bfloat16().float()
        return self.wan.encode(pixels.to(self.device)).cpu()

    def encoding(self):
        return self._active_wan(self.wan.model.encoder, self.wan.model.conv1)

    def encode_first_frame(self, image, *, width, height):
        frame = resizecrop(image, height, width).resize((width, height), Image.Resampling.LANCZOS)
        return self._encode_video(np.array(frame)[None], first_frame=True)

    def encode_frames(self, frames):
        return self._encode_video(frames)

    @torch.inference_mode()
    def decode_video(self, video, decoder, fps):
        if decoder == "wan":
            with self._active_wan(self.wan.model.conv2, self.wan.model.decoder):
                frames = video_pixels(self.wan.decode(video.to(self.device, torch.float32)))
        else:
            with temporary_device_weights(self.turbo, device=self.device, enabled=self.offload):
                frames = decode_turbo(self.turbo, video.to(self.device))
        return torch.cat((frames, frames[-1:])) if tail_frames(fps) else frames

    @torch.inference_mode()
    def decode_audio(self, audio):
        return self.audio.decode(audio)
