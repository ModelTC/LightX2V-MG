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

"""MAGI-2 offline generation, one process a GPU under torchrun; rank 0 writes the videos. The checkpoint and model
directories come from the environment (see ``scripts/run_magi2_s5000.sh``, which wraps the calls below):

    # Image-to-video, prompt from a file
    torchrun --standalone --nproc_per_node=8 -m lightx2v.models.networks.magi2_s5000.generate \
        --image assets/sample_000.png --prompt-file assets/sample_000.txt --output output/

    # Text-to-video, inline prompt
    torchrun --standalone --nproc_per_node=8 -m lightx2v.models.networks.magi2_s5000.generate --prompt "A red fox walks through falling snow"

    # Reference-to-video: reference images, videos (with their own audio track) and audios, in slot order
    torchrun --standalone --nproc_per_node=8 -m lightx2v.models.networks.magi2_s5000.generate --prompt-file prompt.txt \
        --references '[{"image_path": "a.png"}, {"video_path": "b.mp4", "audio_path": "b.mp4"}, {"audio_path": "c.wav"}]'

    # A batch: a JSON list of {prompt | prompt_file, image?, seconds?, references?}
    torchrun --standalone --nproc_per_node=8 -m lightx2v.models.networks.magi2_s5000.generate --samples assets/demo_samples.json

``<output>/timings.json`` holds each sample's stage times.
"""

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Optional

import imageio
import imageio_ffmpeg
import numpy as np
import soundfile as sf
import torch.distributed as dist
from PIL import Image

from lightx2v.models.networks.magi2_s5000.common.logger import print_rank_0
from lightx2v.models.networks.magi2_s5000.config import magi2_config
from lightx2v.models.networks.magi2_s5000.distributed.init import initialize
from lightx2v.models.networks.magi2_s5000.pipeline.pipeline import BASE_SIZES, Magi2Pipeline, Magi2Result
from lightx2v.models.networks.magi2_s5000.pipeline.sr import MAX_LR_LATENTS

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
# prctl(2) options
PR_SET_THP_DISABLE, PR_GET_THP_DISABLE = 41, 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MAGI-2 offline video generation.")
    parser.add_argument("--prompt", default=None, help="Inline prompt text.")
    parser.add_argument("--prompt-file", default=None, help="A .txt file holding the prompt.")
    parser.add_argument("--image", default=None, help="First-frame image or video; omit for text-to-video.")
    parser.add_argument(
        "--references",
        default=None,
        help='JSON list of reference slots: {"image_path"}, {"video_path"[, "audio_path"]} or {"audio_path"}.',
    )
    parser.add_argument("--samples", default=None, help="JSON list of samples, instead of --prompt / --image / --references.")
    parser.add_argument("--output", default="output", help="Output directory.")
    parser.add_argument("--aspect-ratio", choices=sorted(BASE_SIZES), default="16:9", help="Aspect ratio of the 1080p output.")
    parser.add_argument("--seconds", type=float, default=10.0, help=f"Clip duration, at most {(MAX_LR_LATENTS - 1) * 4 / 12.5:g}s.")
    parser.add_argument("--num-inference-steps", type=int, default=8, help="Base denoise steps (the DMD base is distilled for 8).")
    parser.add_argument("--sr-num-inference-steps", type=int, default=None, help="SR denoise steps (default: the config's).")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples and (args.prompt or args.prompt_file or args.image or args.references):
        parser.error("--samples carries its own prompts and media; pass it on its own")
    if not (args.samples or args.prompt or args.prompt_file):
        parser.error("pass a prompt with --prompt, --prompt-file or --samples")
    return args


def _read_prompt(entry: dict) -> str:
    if entry.get("prompt_file"):
        with open(entry["prompt_file"]) as handle:
            return handle.read().strip()
    return entry["prompt"]


def _samples(args: argparse.Namespace) -> list[dict]:
    if args.samples:
        with open(args.samples) as handle:
            entries = json.load(handle)
    else:
        references = json.loads(args.references) if args.references else None
        entries = [{"prompt": args.prompt, "prompt_file": args.prompt_file, "image": args.image, "references": references}]
    return [
        {
            "prompt": _read_prompt(e),
            "image": e.get("image"),
            "seconds": float(e.get("seconds", args.seconds)),
            "references": e.get("references"),
        }
        for e in entries
    ]


def _first_frame(path: Optional[str]) -> Optional[Image.Image]:
    """The image a request starts from: the file itself, or the first frame of a video."""
    if not path:
        return None
    if path.lower().endswith(IMAGE_SUFFIXES):
        return Image.open(path).convert("RGB")
    reader = imageio.get_reader(path)
    try:
        return Image.fromarray(reader.get_next_data()).convert("RGB")
    finally:
        reader.close()


@contextmanager
def _no_transparent_hugepages():
    """x264 madvises its frame buffers into huge pages and then stalls in direct compaction on a host whose memory
    the pinned weights fragment; the ffmpeg process imageio forks inherits the opt-out."""
    libc = ctypes.CDLL(None)
    previous = libc.prctl(PR_GET_THP_DISABLE, 0, 0, 0, 0)
    libc.prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0)
    try:
        yield
    finally:
        libc.prctl(PR_SET_THP_DISABLE, previous, 0, 0, 0)


def _x264_args(scale: Optional[tuple[int, int]], threads: str) -> list[str]:
    # mbtree's lookahead runs serially inside x264 and would make the encode single-core.
    args = ["-vf", f"scale={scale[0]}:{scale[1]}"] if scale else []
    return args + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "17", "-preset", "medium", "-threads", threads, "-x264-params", "mbtree=0"]


def _encode_segments(frames, fps: float, root: str, scale: Optional[tuple[int, int]], segments: int, ffmpeg: str) -> list[str]:
    """H.264 files of ``segments`` contiguous frame ranges, encoded by as many x264 processes at once (each with its
    share of the CPUs); the concat demuxer joins them without re-encoding, every segment opening on an IDR frame."""
    count, (height, width) = len(frames), frames.shape[1:3]
    bounds = [count * k // segments for k in range(segments + 1)]
    threads = str(max(2, len(os.sched_getaffinity(0)) // segments))
    paths, procs = [], []
    for k in range(segments):
        paths.append(f"{root}.tmp_seg{k}.mp4")
        cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps}", "-i", "-"]
        procs.append(subprocess.Popen(cmd + _x264_args(scale, threads) + [paths[-1]], stdin=subprocess.PIPE))

    def feed(k: int) -> None:
        procs[k].stdin.write(np.ascontiguousarray(frames[bounds[k] : bounds[k + 1]]).tobytes())
        procs[k].stdin.close()

    with ThreadPoolExecutor(segments) as pool:
        list(pool.map(feed, range(segments)))
    for proc in procs:
        if proc.wait() != 0:
            raise RuntimeError(f"x264 segment encode failed with exit code {proc.returncode}")
    return paths


def save_mp4(result: Magi2Result, path: str, scale: Optional[tuple[int, int]] = None) -> None:
    """H.264 video with AAC audio; ``scale`` (width, height) resizes the SR's 32 px grid output, e.g. 1088 -> 1080.
    MAGI2_X264_SEGMENTS=N (N > 1) encodes N contiguous frame ranges in parallel and joins them (see _encode_segments);
    rank 0 encodes alone while the other ranks wait, so a single x264 leaves most of the host's cores idle."""
    root = os.path.splitext(path)[0]
    audio_path = f"{root}.tmp_audio.wav"
    # The LightX2V runtime ships ffmpeg through imageio-ffmpeg only.
    ffmpeg = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    segments = max(1, min(int(os.environ.get("MAGI2_X264_SEGMENTS", "1") or 1), len(result.video)))
    sf.write(audio_path, result.audio, result.sample_rate)
    with _no_transparent_hugepages():
        if segments > 1:
            parts = _encode_segments(result.video, result.fps, root, scale, segments, ffmpeg)
            listing = f"{root}.tmp_segments.txt"
            with open(listing, "w") as f:
                f.writelines(f"file '{os.path.abspath(p)}'\n" for p in parts)
            video_in = ["-f", "concat", "-safe", "0", "-i", listing]
        else:
            video_path = f"{root}.tmp_video.mp4"
            # mbtree's lookahead runs serially inside x264 and would make the encode single-core.
            params = (["-vf", f"scale={scale[0]}:{scale[1]}"] if scale else []) + [
                "-crf", "17", "-preset", "medium", "-threads", os.environ.get("MAGI2_X264_THREADS", "8"), "-x264-params", "mbtree=0", "-loglevel", "error"]
            imageio.mimwrite(
                video_path, result.video, fps=result.fps, codec="libx264", quality=None, pixelformat="yuv420p", output_params=params
            )
            parts, listing, video_in = [video_path], None, ["-i", video_path]
    cmd = [ffmpeg, "-y", "-loglevel", "error", *video_in, "-i", audio_path]
    cmd += ["-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", path]
    subprocess.run(cmd, check=True)
    for p in parts + [audio_path] + ([listing] if listing else []):
        os.remove(p)


def main() -> None:
    args = parse_args()
    config = magi2_config()
    initialize(config)
    sr_steps = args.sr_num_inference_steps or config.evaluation_config.sr_num_inference_steps
    started = time.perf_counter()
    pipeline = Magi2Pipeline(config)
    load_s = time.perf_counter() - started
    print_rank_0(f"[magi2] models loaded in {load_s:.1f}s")

    rank = dist.get_rank()
    host_group = pipeline.host_group
    samples = _samples(args)
    if rank == 0:
        os.makedirs(args.output, exist_ok=True)
    timings = []
    for index, sample in enumerate(samples):
        started = time.perf_counter()
        result = pipeline.generate(
            prompt=sample["prompt"],
            image=_first_frame(sample["image"]),
            seconds=sample["seconds"],
            aspect_ratio=args.aspect_ratio,
            steps=args.num_inference_steps,
            sr_steps=sr_steps,
            seed=args.seed + index,
            references=sample["references"],
        )
        if rank == 0:
            path = os.path.join(args.output, f"sample_{index:03d}.mp4")
            save_mp4(result, path)
            entry = {"sample": index, "save_path": path, **result.timings, "request_s": round(time.perf_counter() - started, 3)}
            timings.append(entry)
            print_rank_0(f"[magi2] sample {index} saved to {path}: {entry}")
        dist.barrier(group=host_group)

    if rank == 0:
        with open(os.path.join(args.output, "timings.json"), "w") as handle:
            json.dump({"aspect_ratio": args.aspect_ratio, "load_s": round(load_s, 1), "requests": timings}, handle, indent=2)
    dist.barrier(group=host_group)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
