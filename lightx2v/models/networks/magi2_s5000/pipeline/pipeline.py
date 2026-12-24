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

"""One magi2 request on every rank: text encode, first-frame and reference encode, base denoise, MoE SR, then decode
on rank 0.

Every stage round-trips its weights between host and device, so one S5000 holds one stage's share at a time.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.common.offload_utils import OffloadMode
from lightx2v.models.networks.magi2_s5000.common.pinned_host import release_host_caches
from lightx2v.models.networks.magi2_s5000.common import print_rank_0

from .base import Magi2Base
from .references import References, base_image, base_video, load_audio, parse_references, sr_image
from .sr import Magi2MoeSr
from .text_encoder import Qwen35TextEncoder
from .vae import Magi2Vae

# (width, height) at 1080p: the 540p-class base and the SR output, on its 32 px grid.
BASE_SIZES = {
    "16:9": (896, 512),
    "9:16": (512, 896),
    "4:3": (832, 624),
    "3:4": (624, 832),
    "1:1": (720, 720),
    "21:9": (1120, 480),
}
SR_SIZES = {
    "16:9": (1920, 1088),
    "9:16": (1088, 1920),
    "4:3": (1664, 1248),
    "3:4": (1248, 1664),
    "1:1": (1440, 1440),
    "21:9": (2240, 960),
}
# The SR doubles the 12.5 fps base.
OUTPUT_FPS = 25.0
# The released bf16 checkpoint generates these directly (25 fps base, no SR), on the VAE's 16 px grid.
DEV_SIZES = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "4:3": (1120, 832),
    "3:4": (832, 1120),
    "1:1": (960, 960),
    "21:9": (1472, 640),
}


@dataclass
class Magi2Result:
    video: np.ndarray  # [T, H, W, C] uint8
    audio: np.ndarray  # [samples, channels] float
    fps: float
    sample_rate: int
    timings: dict = field(default_factory=dict)


def latent_lengths(seconds: float, video_fps: float, stride: int) -> tuple[int, int]:
    """(video, audio) latent lengths of a ``seconds`` clip: the ``1 + stride * k`` frames at ``video_fps`` within it,
    and the 1024-sample audio frames at 44.1 kHz covering it."""
    frames = seconds * video_fps
    if math.isclose(frames, round(frames), abs_tol=1e-6):
        frames = round(frames)
    return max(1, int((frames - 1) // stride + 1)), max(1, math.ceil(seconds * 44100 / 1024))


class Magi2Pipeline:
    def __init__(self, config):
        ec = config.evaluation_config
        self.config = ec
        self.rank = dist.get_rank()
        # The rank that VAE-encodes the request's first frame and references: rank 0 on one node; on several nodes
        # the second node's first rank, which encodes them while the first node runs the text encoder.
        world = dist.get_world_size()
        local = int(os.environ.get("LOCAL_WORLD_SIZE", world))
        self.media_rank = local if world > local else 0
        self.text_encoder = Qwen35TextEncoder(ec.txt_model_path, OffloadMode.ROUNDTRIP)
        self.vae = Magi2Vae(ec, encoder_ranks=(0, self.media_rank))
        self.base = Magi2Base(config)
        # Dev-bf16 (no sr_model_path): the release is base-only; its TurboVAE decodes the base latents.
        self.sr = Magi2MoeSr(config) if ec.sr_model_path else None
        # Ranks waiting on rank 0's work (the media encode, the decode and save) wait on the host: MUSA kills a
        # collective kernel left waiting long.
        self.host_group = dist.new_group(backend="gloo")
        release_host_caches()

    @staticmethod
    def _run(build: Callable[[], list[torch.Tensor]]):
        """``build``'s tensors on the device, or the error it raised."""
        try:
            return [t.to(PLATFORM.device()).contiguous() for t in build()]
        except Exception as error:  # noqa: BLE001 - re-raised on every rank by _from_rank
            return error

    def _from_rank(self, src: int, build: Callable[[], list[torch.Tensor]], built=None) -> list[torch.Tensor]:
        """The tensors ``build`` makes on rank ``src`` (or ``built``, its result made earlier there), on every rank;
        the error it raised raises on every rank."""
        head = None
        if self.rank == src:
            tensors = built if built is not None else self._run(build)
            head = tensors if isinstance(tensors, Exception) else [(t.shape, t.dtype) for t in tensors]
        box = [head]
        dist.broadcast_object_list(box, src=src, group=self.host_group)
        if isinstance(box[0], Exception):
            raise box[0]
        if self.rank != src:
            tensors = [torch.empty(shape, dtype=dtype, device=PLATFORM.device()) for shape, dtype in box[0]]
        for tensor in tensors:
            dist.broadcast(tensor, src=src)
        return tensors

    def _encode_text(self, prompt: str, groups: list) -> torch.Tensor:
        """The prompt's features on every rank. Several nodes: only the first node runs the text encoder (the same
        node-local TP as one node) and rank 0 broadcasts its result. Each node encoding for itself gave the second
        node features a bf16 rounding apart (its TP all-reduce sums in another order, and not the same one every
        run), and the base's first steps grow such a difference into another composition."""
        world = dist.get_world_size() if dist.is_initialized() else 1
        local = int(os.environ.get("LOCAL_WORLD_SIZE", world))
        if world <= local:
            return self.text_encoder.encode(prompt, groups)
        context = self.text_encoder.encode(prompt, groups) if self.rank < local else None
        head = [(tuple(context.shape), context.dtype) if self.rank == 0 else None]
        dist.broadcast_object_list(head, src=0, group=self.host_group)
        if self.rank >= local:
            context = torch.empty(head[0][0], dtype=head[0][1], device=PLATFORM.device())
        dist.broadcast(context, src=0)
        return context

    def _media_build(self, image: Optional[Image.Image], base_size: tuple[int, int], refs: References):
        """The builder of the request's media latents (first frame, then the references' audios, base images, videos
        and SR images), None when the request has none."""
        if image is None and not refs.groups:
            return None
        vae = self.vae

        def build() -> list[torch.Tensor]:
            first = [vae.encode_image(image, base_size[1], base_size[0])] if image is not None else []
            if not refs.groups:
                return first
            audios = [vae.encode_audio(load_audio(path, own)) for path, own in zip(refs.audios, refs.own_tracks)]
            images = [vae.encode_frames(base_image(path)) for path in refs.images]
            videos = [vae.encode_frames(base_video(path)) for path in refs.videos]
            sr_images = [vae.encode_frames(sr_image(path)) for path in refs.images]
            return first + audios + images + videos + sr_images

        return build

    def _references(self, refs: References, latents: list[torch.Tensor]) -> tuple[dict, dict]:
        """The base's and the SR's reference latents, as their ``ModelInput`` ``ref_*`` fields: the base takes every
        reference, the SR the images re-encoded at 1080p class and the base's videos."""
        latents = iter(latents if refs.groups else [])
        kinds = (refs.audios, refs.images, refs.videos, refs.images)
        audios, images, videos, sr_images = ([next(latents) for _ in paths] for paths in kinds)
        base = dict(
            ref_audio_feats=[audio[0] for audio in audios],
            ref_image_feats=images,
            ref_video_feats=videos,
            ref_audio_video_indices=refs.audio_video_indices,
        )
        return base, dict(ref_image_feats=sr_images, ref_video_feats=videos)

    def _synced(self, timings: dict, name: str, start: float) -> float:
        PLATFORM.synchronize()
        now = time.perf_counter()
        timings[name] = round(now - start, 3)
        return now

    @torch.inference_mode()
    def generate(
        self,
        prompt: str,
        image: Optional[Image.Image],
        seconds: float,
        aspect_ratio: str,
        steps: int,
        sr_steps: int,
        seed: int,
        references: Optional[list[dict]] = None,
    ) -> Optional[Magi2Result]:
        """The request's 1080p 25 fps video and its audio on rank 0, None on the other ranks. ``references`` are the
        request's ``reference_groups`` (see :mod:`inference.pipeline.references`)."""
        ec = self.config
        if self.sr is None:
            base_size = sr_size = DEV_SIZES[aspect_ratio]
        else:
            base_size, sr_size = BASE_SIZES[aspect_ratio], SR_SIZES[aspect_ratio]
        video_latents, audio_latents = latent_lengths(seconds, float(ec.data_proxy_config.video_fps), int(ec.vae_stride[0]))
        latent_shape = (video_latents, base_size[1] // ec.vae_stride[1], base_size[0] // ec.vae_stride[2])
        refs = parse_references(references)
        print_rank_0(
            f"[magi2] {seconds}s {aspect_ratio}: base {base_size} latent {latent_shape}, SR {sr_size}, references "
            f"{len(refs.images)} images {len(refs.videos)} videos {len(refs.audios)} audios"
        )

        timings: dict = {}
        torch.manual_seed(seed)
        start = self._synced(timings, "start", time.perf_counter())
        build = self._media_build(image, base_size, refs)
        # Several nodes: the media rank (second node) encodes the media while the first node encodes the text.
        built = self._run(build) if build is not None and self.media_rank != 0 and self.rank == self.media_rank else None
        context = self._encode_text(prompt, refs.groups)
        start = self._synced(timings, "text_encode_s", start)
        dump = os.environ.get("MAGI2_DUMP_DIR", "")
        if dump and self.rank == 0:
            # The prompt features every rank uses, to compare layouts (8 vs 16 cards) at the text encoder's output.
            os.makedirs(dump, exist_ok=True)
            torch.save(context.float().cpu(), os.path.join(dump, "context.pt"))
        media = self._from_rank(self.media_rank, build, built) if build is not None else []
        if dump and self.rank == 0 and media:
            # The media latents every rank uses (first frame, references), built on the media rank under two nodes.
            torch.save([m.float().cpu() for m in media], os.path.join(dump, "media.pt"))
        first_frame = media[0] if image is not None else None
        base_refs, sr_refs = self._references(refs, media[1:] if image is not None else media)
        start = self._synced(timings, "media_encode_s", start)
        latent, audio_latent = self.base.denoise(context, first_frame, latent_shape, audio_latents, steps, base_refs)
        start = self._synced(timings, "base_s", start)
        if self.sr is not None:
            latent = self.sr.upscale(latent, sr_size[1], sr_size[0], sr_steps, sr_refs)
            start = self._synced(timings, "sr_s", start)
        # The double-fps SR's 2 f - 1 frames end one frame short of the clip: repeat the last.
        video = self.vae.decode_video(latent, tail_frames=1)
        start = self._synced(timings, "video_decode_s", start)
        del timings["start"]
        if self.rank != 0:
            return None

        audio = self.vae.decode_audio(audio_latent)
        start = self._synced(timings, "audio_decode_s", start)
        return Magi2Result(video=video, audio=audio, fps=OUTPUT_FPS, sample_rate=self.vae.sample_rate, timings=timings)
