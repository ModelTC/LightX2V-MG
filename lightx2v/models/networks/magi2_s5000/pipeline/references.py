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

"""Reference images, videos and audios of a request, read as magi2 was trained on them.

``reference_groups`` lists the reference slots in order, each ``{"image_path"}``, ``{"video_path"[, "audio_path"]}``
or ``{"audio_path"}``; a video's ``audio_path`` is the track that plays with it (often the video file itself). The
text encoder reads every slot through Qwen (images and videos by its vision tower, an audio as a placeholder); the
VAEs encode them as clean condition latents: an image fitted to its training aspect bucket, a video at 12.5 fps and
about 896x512, an audio at 44.1 kHz. The SR re-encodes the images at 1080p class and reuses the video latents.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageOps

MAX_IMAGES, MAX_VIDEOS, MAX_AUDIOS = 30, 10, 10  # a video's own track counts with its video
# Each video and standalone audio runs 2-30 s, and the videos and the standalone audios 30 s each in all; only their
# first 30 s are read. A container's duration may miss the nominal length by a frame or an AAC priming packet.
MIN_CLIP_SECONDS, MAX_SECONDS, _SLACK_SECONDS = 2.0, 30.0, 0.1
# (width, height) of the base's reference image buckets.
IMAGE_BUCKETS = (
    (1024, 1024), (1200, 896), (896, 1200), (1248, 832), (832, 1248), (1360, 768), (768, 1360),
    (1440, 720), (720, 1440), (1568, 672), (1776, 592), (592, 1776), (2048, 512), (512, 2048),
)  # fmt: skip
VIDEO_PIXELS, VIDEO_FPS = 896 * 512, 12.5
# The SR's reference images: aspect kept, area and long side capped, never upsampled, sides floored to 32 px.
SR_AREA, SR_LONG_SIDE = 1920 * 1080, 1920
# Qwen samples a reference video at 2 fps, at most 768 frames.
QWEN_VIDEO_FPS, QWEN_MAX_FRAMES = 2.0, 768
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

_DURATION = re.compile(r"^  Duration: (\d+):(\d+):(\d+(?:\.\d+)?),", re.MULTILINE)
_STREAM = re.compile(r"^\s*Stream #")
_SAR = re.compile(r"\[SAR (\d+):(\d+) DAR")
_ROTATION = re.compile(r"display ?matrix: rotation of (-?\d+(?:\.\d+)?)|^\s*rotate\s*: (-?\d+(?:\.\d+)?)", re.I | re.M)


@dataclass
class References:
    groups: list[dict] = field(default_factory=list)  # the slots in order
    images: list[str] = field(default_factory=list)
    videos: list[str] = field(default_factory=list)
    audios: list[str] = field(default_factory=list)
    # The video an audio is the track of, -1 for a standalone one; and whether it is that video file's own track.
    audio_video_indices: list[int] = field(default_factory=list)
    own_tracks: list[bool] = field(default_factory=list)


def parse_references(value) -> References:
    """``value`` (a list of groups, or its JSON) checked against the limits and split by kind."""
    if isinstance(value, str):
        value = json.loads(value) if value.strip() else []
    if not isinstance(value or [], list):
        raise ValueError("reference_groups must be a list")
    refs = References()
    for group in value or []:
        paths = {k: group[k] for k in ("image_path", "video_path", "audio_path") if isinstance(group, dict) and group.get(k)}
        if not paths or "image_path" in paths and len(paths) != 1:
            raise ValueError(f"a reference group is an image, a video with an optional audio, or an audio: {group}")
        video = paths.get("video_path")
        if video is not None and paths.get("audio_path") == video and not _has_audio(video):
            del paths["audio_path"]  # a silent video's own track
        refs.groups.append(paths)
        if "image_path" in paths:
            refs.images.append(paths["image_path"])
        if video is not None:
            refs.videos.append(video)
        if "audio_path" in paths:
            refs.audios.append(paths["audio_path"])
            refs.audio_video_indices.append(len(refs.videos) - 1 if video is not None else -1)
            refs.own_tracks.append(paths["audio_path"] == video)
    _check_limits(refs)
    return refs


def _check_limits(refs: References) -> None:
    standalone = [path for path, video in zip(refs.audios, refs.audio_video_indices) if video == -1]
    kinds = (("images", refs.images, MAX_IMAGES), ("videos", refs.videos, MAX_VIDEOS), ("audios", standalone, MAX_AUDIOS))
    errors = [f"at most {limit} reference {name} are supported, got {len(paths)}" for name, paths, limit in kinds if len(paths) > limit]
    low, high = MIN_CLIP_SECONDS - _SLACK_SECONDS, MAX_SECONDS + _SLACK_SECONDS
    for name, paths in (("videos", refs.videos), ("audios", standalone)):
        seconds = [s for s in map(media_seconds, paths) if s is not None]
        errors += [
            f"reference {name} run {MIN_CLIP_SECONDS:g}-{MAX_SECONDS:g} s each, got {s:.2f} s"
            for s in seconds
            if not low <= s <= high
        ]
        if sum(seconds) > MAX_SECONDS + _SLACK_SECONDS * len(seconds):
            errors.append(f"reference {name} run at most {MAX_SECONDS:g} s in all, got {sum(seconds):.2f} s")
    if errors:
        raise ValueError("; ".join(errors))


@lru_cache(maxsize=256)
def _report(path: str) -> str:
    """``ffmpeg -i``'s report on ``path``."""
    return subprocess.run([FFMPEG, "-hide_banner", "-i", path], capture_output=True, text=True, errors="replace").stderr


def media_seconds(path: str) -> Optional[float]:
    match = _DURATION.search(_report(path))
    return None if match is None else int(match[1]) * 3600 + int(match[2]) * 60 + float(match[3])


def _has_audio(path: str) -> bool:
    return any(_STREAM.match(line) and ": Audio:" in line for line in _report(path).splitlines())


def video_size(path: str) -> tuple[int, int]:
    """The displayed (width, height) of the first video stream other than cover art: the coded width scaled by the
    sample aspect ratio, and the sides swapped under a 90 or 270 degree rotation (ffmpeg decodes it upright)."""
    lines = _report(path).splitlines()
    for index, line in enumerate(lines):
        if not _STREAM.match(line) or ": Video:" not in line or "(attached pic)" in line:
            continue
        size = re.search(r"\b(\d{2,5})x(\d{2,5})\b", line.split(": Video:", 1)[1])
        if size is None:
            break
        width, height = int(size[1]), int(size[2])
        if (sar := _SAR.search(line)) and int(sar[1]) > 0 and int(sar[2]) > 0:
            width = round(width * int(sar[1]) / int(sar[2]))
        block = []
        for follow in lines[index + 1 :]:
            if _STREAM.match(follow) or not follow.startswith(" "):
                break
            block.append(follow)
        rotation = 0.0
        for match in _ROTATION.finditer("\n".join(block)):
            rotation = float(match[1] or match[2])
        return (height, width) if round(rotation) % 180 else (width, height)
    raise ValueError(f"cannot read the video size of {path}")


def _ffmpeg_frames(path: str, width: int, height: int, filters: str, *extra: str) -> np.ndarray:
    """[T, height, width, 3] uint8 frames of the first video stream of ``path``'s first 30 s through ``filters``."""
    command = [FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "1", "-filter_threads", "1"]
    command += ["-t", f"{MAX_SECONDS:g}", "-i", path, "-map", "0:V:0", "-an", "-sn", "-vf", filters, *extra]
    stdout = subprocess.run([*command, "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"], capture_output=True, check=True).stdout
    if not stdout or len(stdout) % (width * height * 3):
        raise ValueError(f"cannot decode the frames of {path}")
    return np.frombuffer(stdout, dtype=np.uint8).reshape(-1, height, width, 3)


def load_image(path: str) -> Image.Image:
    """The image upright, at its own size."""
    with Image.open(path) as source:
        source.load()
        return ImageOps.exif_transpose(source).convert("RGB")


def base_image(path: str) -> np.ndarray:
    """[1, H, W, 3] uint8: the image fitted into its nearest-aspect bucket, padded with black."""
    image = load_image(path)
    ratio = math.log(image.width / image.height)
    width, height = min(IMAGE_BUCKETS, key=lambda size: abs(ratio - math.log(size[0] / size[1])))
    fitted = ImageOps.contain(image, (width, height), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(fitted, ((width - fitted.width) // 2, (height - fitted.height) // 2))
    return np.asarray(canvas).copy()[None]


def sr_image(path: str) -> np.ndarray:
    """[1, H, W, 3] uint8: the image resized to cover its 1080p-class size, centre-cropped."""
    image = np.asarray(load_image(path))
    height, width = image.shape[:2]
    scale = min(1.0, math.sqrt(SR_AREA / (width * height)), SR_LONG_SIDE / max(width, height))
    out_w, out_h = (max(32, int(side * scale + 1e-6) // 32 * 32) for side in (width, height))
    cover = max(out_h / height, out_w / width)
    cover_h, cover_w = max(out_h, int(round(height * cover))), max(out_w, int(round(width * cover)))
    resized = np.asarray(Image.fromarray(image).resize((cover_w, cover_h), Image.LANCZOS))
    top, left = (cover_h - out_h) // 2, (cover_w - out_w) // 2
    return np.ascontiguousarray(resized[top : top + out_h, left : left + out_w])[None]


def area_resize(width: int, height: int, max_pixels: int, multiple: int = 16) -> tuple[int, int]:
    """The ``multiple`` px grid size nearest the source's aspect ratio with at most ``max_pixels`` and at most the
    source's area; one side may grow while the other shrinks."""
    limit = min(width * height, max_pixels)
    cells = limit // (multiple * multiple)
    if cells < 1:
        raise ValueError(f"a {width}x{height} video cannot fit one {multiple}x{multiple} cell")
    if width % multiple == height % multiple == 0 and width * height <= limit:
        return width, height
    scale = math.sqrt(limit / (width * height))
    ideal_w, ideal_h = width * scale / multiple, height * scale / multiple
    if min(ideal_w, ideal_h) < 1:
        return (multiple, cells * multiple) if ideal_w < ideal_h else (cells * multiple, multiple)
    floor_ceil_w = {max(1, math.floor(ideal_w)), max(1, math.ceil(ideal_w))}
    floor_ceil_h = {max(1, math.floor(ideal_h)), max(1, math.ceil(ideal_h))}
    candidates = {(w, h) for w in floor_ceil_w for h in floor_ceil_h if w * h <= cells}
    candidates |= {(w, max(1, min(math.ceil(ideal_h), cells // w))) for w in floor_ceil_w if w <= cells}
    candidates |= {(max(1, min(math.ceil(ideal_w), cells // h)), h) for h in floor_ceil_h if h <= cells}
    w, h = min(candidates, key=lambda size: (abs(math.log((size[0] / size[1]) / (width / height))), -size[0] * size[1]))
    return w * multiple, h * multiple


def base_video(path: str) -> np.ndarray:
    """[1 + 4 k, H, W, 3] uint8: the video's first 30 s at 12.5 fps and :func:`area_resize` under 896x512, from the
    file's start (as its own track, :func:`load_audio`), the last frame repeated up to 1 + 4 k frames."""
    width, height = area_resize(*video_size(path), VIDEO_PIXELS)
    frames = _ffmpeg_frames(path, width, height, f"fps={VIDEO_FPS:g}:start_time=0,scale={width}:{height}:flags=lanczos")
    return np.concatenate([frames, np.repeat(frames[-1:], (1 - len(frames)) % 4, axis=0)])


def qwen_video(path: str, video_processor) -> tuple[list[Image.Image], float]:
    """The frames Qwen reads of the video's first 30 s, at Qwen's own resize of them, and their rate."""
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    def size_value(name: str) -> int:
        size = video_processor.size
        return int(getattr(size, name, None) or size[name])

    width, height = video_size(path)
    seconds = min(media_seconds(path) or 0.0, MAX_SECONDS)
    if seconds <= 0:
        raise ValueError(f"cannot read the duration of {path}")
    max_frames = min(QWEN_MAX_FRAMES, video_processor.max_frames)
    fps = min(QWEN_VIDEO_FPS, (max_frames - 1) / seconds)
    height, width = smart_resize(
        num_frames=max(2, min(max_frames, math.ceil(seconds * fps))),
        height=height,
        width=width,
        temporal_factor=video_processor.temporal_patch_size,
        factor=video_processor.patch_size * video_processor.merge_size,
        min_pixels=size_value("shortest_edge"),
        max_pixels=size_value("longest_edge"),
    )
    filters = f"fps={fps:.10f},scale={width}:{height}:flags=lanczos"
    frames = _ffmpeg_frames(path, width, height, filters, "-frames:v", str(max_frames))
    images = [Image.fromarray(frame) for frame in frames]
    return images if len(images) > 1 else images * 2, fps


def load_audio(path: str, own_track: bool = False) -> np.ndarray:
    """[2, samples] float32: the first audio stream's first 30 s at 44.1 kHz stereo, its RMS at most -31 dBFS.
    ``own_track``: the track of the video ``path``, padded with silence where it starts later than the frames."""
    command = [FFMPEG, "-hide_banner", "-loglevel", "error", "-threads", "1", "-t", f"{MAX_SECONDS:g}", "-i", path]
    command += ["-map", "0:a:0", "-vn", *(["-af", "aresample=async=1:first_pts=0"] if own_track else [])]
    command += ["-ac", "2", "-ar", "44100", "-acodec", "pcm_f32le", "-f", "f32le", "pipe:1"]
    stdout = subprocess.run(command, capture_output=True, check=True).stdout
    if not stdout or len(stdout) % 8:
        raise ValueError(f"{path} has no decodable audio")
    waveform = np.frombuffer(stdout, dtype="<f4").reshape(-1, 2).T.copy()
    if not np.isfinite(waveform).all():
        raise ValueError(f"{path} has non-finite audio samples")
    rms = float(np.sqrt(np.mean(waveform**2)))
    if rms:
        waveform *= min(1.0, 10 ** (-31 / 20) / rms)
    return waveform
