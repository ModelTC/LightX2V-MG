# SPDX-License-Identifier: Apache-2.0
"""Rank-zero conditioning and media decoding for MAGI-2."""

from contextlib import contextmanager

import numpy as np
import torch
import transformers
from PIL import Image

from lightx2v.common.offload.module_adapter import temporary_device_weights
from lightx2v.models.audio_encoders.hf.magi2 import load_magi2_ear_vae
from lightx2v.models.input_encoders.hf.magi2.joint_qwen35_encoder import TRANSFORMERS_VERSION, Magi2JointQwen35Encoder
from lightx2v.models.networks.magi2.references import load_first_frame_image, load_reference_audio, parse_groups, prepare_reference_image, prepare_reference_video, split_groups
from lightx2v.models.video_encoders.hf.magi2 import load_magi2_turbo_vae
from lightx2v.models.video_encoders.hf.magi2.base_vae import decode_turbo, load_base_wan_vae, video_pixels
from lightx2v.models.video_encoders.hf.magi2.turbo_vae import resizecrop


class Magi2Conditions:
    def __init__(self, config: dict, device: torch.device):
        if transformers.__version__ != TRANSFORMERS_VERSION:
            raise RuntimeError(f"MAGI-2 requires transformers=={TRANSFORMERS_VERSION} for Qwen chat and video preprocessing")
        self.device = device
        self.offload = config["vae_cpu_offload"]
        self.text = Magi2JointQwen35Encoder(
            checkpoint_dir=config["text_encoder_ckpt"],
            device=device,
            cpu_offload=config["text_encoder_cpu_offload"],
            pin_cpu_weights=config["pin_cpu_memory"],
            devices=config.get("text_encoder_devices", 1),
        )
        self.wan = load_base_wan_vae(config["video_vae_ckpt"], device, self.offload)
        self.turbo = None
        if config["video_decoder"] == "turbo":
            # Only the Wan encoder is used for image and reference conditioning.
            self.wan.model.conv2.to_empty(device="meta")
            self.wan.model.decoder.to_empty(device="meta")
            self.turbo = load_magi2_turbo_vae(component_path=config["turbo_vae_ckpt"], device=device, cpu_offload=self.offload)
        if config["use_compile"]:
            self.wan.compile_encoder()
            if config["video_decoder"] == "wan":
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

    @torch.inference_mode()
    def encode(self, prompt, image_path, reference_groups, height, width):
        groups = parse_groups(reference_groups)
        text = self.text.encode_local(prompt, groups)
        image_paths, video_paths, audio_paths, parents = split_groups(groups)
        image, images, videos, audios = None, [], [], []
        if image_path or image_paths or video_paths:
            with self._active_wan(self.wan.model.encoder, self.wan.model.conv1):
                if image_path:
                    frame = resizecrop(load_first_frame_image(image_path), height, width).resize((width, height), Image.Resampling.LANCZOS)
                    image = self._encode_video(np.array(frame)[None], first_frame=True)
                images = [self._encode_video(prepare_reference_image(path)) for path in image_paths]
                videos = [self._encode_video(prepare_reference_video(path)) for path in video_paths]
        if audio_paths:
            own_track = [parent >= 0 and path == video_paths[parent] for path, parent in zip(audio_paths, parents)]
            audios = self.audio.encode_many(torch.from_numpy(load_reference_audio(path, own_track=own)) for path, own in zip(audio_paths, own_track))
        return dict(text=text, first_frame=image, audio_parents=parents, ref_images=images, ref_videos=videos, ref_audios=audios)

    @torch.inference_mode()
    def decode_video(self, video):
        if self.turbo is None:
            with self._active_wan(self.wan.model.conv2, self.wan.model.decoder):
                frames = video_pixels(self.wan.decode(video.to(self.device, torch.float32)))
        else:
            with temporary_device_weights(self.turbo, device=self.device, enabled=self.offload):
                frames = decode_turbo(self.turbo, video.to(self.device))
        return torch.cat((frames, frames[-1:]))

    @torch.inference_mode()
    def decode_audio(self, audio):
        return self.audio.decode(audio)
