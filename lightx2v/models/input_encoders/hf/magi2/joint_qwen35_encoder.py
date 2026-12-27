# SPDX-License-Identifier: Apache-2.0
"""Rank-0 multimodal Qwen3.5-27B joint prompt/reference encoder with low-VRAM async block streaming."""

from __future__ import annotations

import json
import math
import os
import subprocess
from typing import Any

import torch
from PIL import Image
from loguru import logger
from transformers import AutoProcessor, Qwen3_5Config, Qwen3_5Model
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionRotaryEmbedding

from lightx2v.common.offload.module_adapter import temporary_device_weights
from lightx2v.models.networks.magi2.checkpoint_io import read_weight_map
from lightx2v.models.networks.magi2.references import (
    FFMPEG,
    MAX_REFERENCE_SECONDS,
    load_image,
    media_seconds,
    video_size,
)
from lightx2v.utils.fp8_f16_accum_checkpoint import ACTIVATION_QMAX
from lightx2v_platform.base.global_var import AI_DEVICE

from .qwen35_encoder import Qwen35EncoderBase, load_qwen_state

torch_device_module = getattr(torch, AI_DEVICE)

# Conditioning text format, verbatim to official MAGI-2.
RULES = "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\naudio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n请结合参考素材理解后面的 User Prompt。\n\n"
USER_PROMPT_LABEL = "User Prompt:"
USER_PROMPT_MARKER = "User Prompt:\n"
AUDIO_PLACEHOLDER = "[音频素材]"
QWEN_VIDEO_FPS = 2.0
QWEN_MAX_VIDEO_FRAMES = 768
TRANSFORMERS_VERSION = "5.17.0"
MAX_PROMPT_TOKENS = 16384
FEATURE_LAYER = 61  # output after layers[61] == hidden_states[-3] of 64 decoder layers
FEATURE_DIM = 5120


def _size_value(size, name: str) -> int:
    value = getattr(size, name, None)
    return int(value if value is not None else size[name])


def _qwen_video_frames(path: str, processor) -> tuple[list[Image.Image], float]:
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize

    width, height = video_size(path)
    seconds = media_seconds(path)
    if not seconds or not math.isfinite(seconds):
        raise ValueError(f"cannot find the duration of {path}")
    seconds = min(seconds, MAX_REFERENCE_SECONDS)
    visual = processor.video_processor
    max_frames = min(QWEN_MAX_VIDEO_FRAMES, visual.max_frames)
    fps = min(QWEN_VIDEO_FPS, (max_frames - 1) / seconds)
    height, width = smart_resize(
        num_frames=max(2, min(max_frames, math.ceil(seconds * fps))),
        height=height,
        width=width,
        temporal_factor=visual.temporal_patch_size,
        factor=visual.patch_size * visual.merge_size,
        min_pixels=_size_value(visual.size, "shortest_edge"),
        max_pixels=_size_value(visual.size, "longest_edge"),
    )
    command = [
        FFMPEG,
        "-hide_banner",
        "-loglevel",
        "error",
        "-threads",
        "1",
        "-filter_threads",
        "1",
        "-t",
        f"{MAX_REFERENCE_SECONDS:g}",
        "-i",
        str(path),
        "-map",
        "0:V:0",
        "-an",
        "-sn",
        "-vf",
        f"fps={fps:.10f},scale={width}:{height}:flags=lanczos",
        "-frames:v",
        str(max_frames),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    stdout = subprocess.run(command, capture_output=True, check=True).stdout
    frame_bytes = width * height * 3
    if not stdout or len(stdout) % frame_bytes:
        raise ValueError(f"could not decode Qwen frames of {path}")
    frames = [Image.frombytes("RGB", (width, height), stdout[i : i + frame_bytes]) for i in range(0, len(stdout), frame_bytes)]
    if len(frames) == 1:
        frames.append(frames[0].copy())
    return frames, fps


def _find_subseq(ids: list[int], needle: list[int], after: int = 0) -> int:
    for index in range(after, len(ids) - len(needle) + 1):
        if ids[index : index + len(needle)] == needle:
            return index
    raise ValueError(f"missing Qwen marker {needle}")


def _map_qwen_key(raw_key: str) -> str | None:
    name = raw_key[len("model.") :] if raw_key.startswith("model.") else raw_key
    if name.startswith(("mtp.", "lm_head.")):
        return None
    return name


def _install_fp8_linears(model: Qwen3_5Model, weight_map: dict[str, str], scheme: str) -> set[str]:
    from lightx2v.models.input_encoders.hf.q_linear import F16AccumQuantLinearFp8, QuantLinearFp8

    scales = {_map_qwen_key(key) for key in weight_map if key.endswith(".weight_scale")}
    quantized = set()
    for name, module in list(model.named_modules()):
        if not isinstance(module, torch.nn.Linear) or f"{name}.weight_scale" not in scales:
            continue
        cls = F16AccumQuantLinearFp8 if scheme == "fp8-f16-accum" else QuantLinearFp8
        linear = cls(module.in_features, module.out_features, bias=module.bias is not None)
        if scheme == "fp8-f16-accum":
            linear.enable_fp8_f16_accum(ACTIVATION_QMAX)
        model.set_submodule(name, linear)
        quantized.add(f"{name}.weight")
    if not quantized:
        raise ValueError("MAGI-2 requires Qwen FP8 weights with per-channel scales")
    return quantized


class Magi2JointQwen35Encoder(Qwen35EncoderBase):
    """Multimodal Qwen features after the first 62 decoder layers."""

    def __init__(
        self,
        *,
        checkpoint_dir: str,
        device: torch.device,
        param_dtype: torch.dtype = torch.bfloat16,
        cpu_offload: bool = True,
        pin_cpu_weights: bool = True,
        load_workers: int = 4,
        direct_io_workers: int = 0,
        quant_scheme: str | None = None,
        devices: int = 1,
    ) -> None:
        import transformers

        super().__init__(checkpoint_dir, device, param_dtype, cpu_offload)

        if transformers.__version__ != TRANSFORMERS_VERSION:
            logger.warning(f"[magi2] official MAGI-2 text encoder expects transformers=={TRANSFORMERS_VERSION}, found {transformers.__version__}; features may differ across versions")
        if quant_scheme not in (None, "fp8-triton", "fp8-f16-accum"):
            raise ValueError(f"Unsupported MAGI-2 text_encoder_quant_scheme: {quant_scheme}")
        self.quant_scheme = quant_scheme
        self.pin_cpu_weights = pin_cpu_weights
        self.devices = devices
        if devices > 1 and (cpu_offload or devices > torch_device_module.device_count()):
            raise ValueError("Qwen layer sharding requires available local devices and text_encoder_cpu_offload=false")

        self.processor = None
        self.model: Qwen3_5Model | None = None
        self.active_layers: int = FEATURE_LAYER + 1  # 62 layers -> output of layers[61] == hidden_states[-3]

        if self.is_src_rank:
            self.processor = AutoProcessor.from_pretrained(checkpoint_dir, local_files_only=True)
            self._load_rank0_model(load_workers=load_workers, direct_io_workers=direct_io_workers)

    def _load_rank0_model(self, *, load_workers: int, direct_io_workers: int) -> None:
        with open(os.path.join(self.checkpoint_dir, "config.json"), encoding="utf-8") as f:
            raw_cfg = json.load(f)

        text_cfg = dict(raw_cfg["text_config"])
        full_layers = int(text_cfg["num_hidden_layers"])
        hidden_size = int(text_cfg["hidden_size"])
        if full_layers != 64 or hidden_size != FEATURE_DIM:
            raise ValueError(f"MAGI-2 requires Qwen3.5-27B (64 layers, width {FEATURE_DIM}), got {full_layers}x{hidden_size}")

        # Keep only the first 62 decoder layers (0..61); layers 62..63 and final norm are unused.
        text_cfg["num_hidden_layers"] = self.active_layers
        text_cfg["layer_types"] = list(text_cfg["layer_types"])[: self.active_layers]
        cfg_dict = dict(raw_cfg)
        cfg_dict["text_config"] = text_cfg
        cfg = Qwen3_5Config(**cfg_dict)
        cfg._attn_implementation = "sdpa"
        cfg.text_config._attn_implementation = "sdpa"
        cfg.vision_config._attn_implementation = "sdpa"

        weight_map = read_weight_map(self.checkpoint_dir)
        with torch.device("meta"):
            model = Qwen3_5Model(cfg)
            fp8_weights = _install_fp8_linears(model, weight_map, self.quant_scheme) if self.quant_scheme else set()

        state = load_qwen_state(model, weight_map, _map_qwen_key, load_workers, direct_io_workers=direct_io_workers)
        target_device = torch.device("cpu") if self.cpu_offload or self.devices > 1 else self.device
        for k in list(state.keys()):
            t = state.pop(k)
            if (k in fp8_weights) != (t.dtype == torch.float8_e4m3fn):
                raise ValueError(f"Qwen checkpoint dtype {t.dtype} for {k} does not match text_encoder_quant_scheme={self.quant_scheme}")
            # Slot copies must retain the FP8 weights and the corresponding FP32 scales.
            dtype = torch.float32 if k.endswith(".weight_scale") else self.param_dtype
            pin = self.cpu_offload and self.pin_cpu_weights and k.startswith("language_model.layers.")
            # A small CPU tensor view would keep its entire prefetched shard alive.
            copy = direct_io_workers > 0 and target_device.type == "cpu" and not pin
            t = t.to(device=target_device, dtype=torch.float8_e4m3fn if k in fp8_weights else dtype, copy=copy)
            if pin:
                t = t.pin_memory()
            state[k] = t

        model.load_state_dict(state, strict=True, assign=True)
        del state

        # Re-materialize non-persistent rotary buffers skipped during meta init.
        lm_rot_cls = type(model.language_model.rotary_emb)
        model.language_model.rotary_emb = lm_rot_cls(cfg.text_config).to(self.device)
        model.visual.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(cfg.vision_config).to(target_device)

        model.eval().requires_grad_(False)
        if self.devices > 1:
            from accelerate import dispatch_model

            # Keep vision and embeddings beside the VAEs and shard only the decoder.
            layout = {"visual": self.device, "language_model.embed_tokens": self.device, "language_model.rotary_emb": self.device, "language_model.norm": self.devices - 1}
            layout.update({f"language_model.layers.{i}": 1 + i * (self.devices - 1) // self.active_layers for i in range(self.active_layers)})
            model = dispatch_model(model, layout, main_device=self.device)
        self.model = model
        logger.info(
            f"[magi2] loaded multimodal Qwen3.5-27B encoder on rank 0 ({self.active_layers}/{full_layers} active layers + visual tower, "
            f"cpu_offload={self.cpu_offload}, {self.quant_scheme} linears={len(fp8_weights)})"
        )

    def _inputs(self, prompt: str, groups: list[dict]) -> tuple[dict, int]:
        from transformers.video_utils import VideoMetadata

        assert self.processor is not None
        content: list[dict[str, Any]] = [{"type": "text", "text": RULES}]
        counts = {"image": 0, "video": 0, "audio": 0}
        metadata = []
        for ordinal, group in enumerate(groups, 1):
            kind = next(k for k in ("image", "video", "audio") if k + "_path" in group)
            counts[kind] += 1
            name = {"image": "figure", "video": "video", "audio": "audio"}[kind]
            content.append({"type": "text", "text": f"ref_{ordinal} / {name}_{counts[kind]}: "})
            path = group[kind + "_path"]
            if kind == "image":
                content.append({"type": "image", "image": load_image(path)})
            elif kind == "video":
                frames, fps = _qwen_video_frames(path, self.processor)
                content.append({"type": "video", "video": frames})
                w, h = frames[0].size
                metadata.append(
                    VideoMetadata(
                        total_num_frames=len(frames),
                        fps=fps,
                        width=w,
                        height=h,
                        duration=len(frames) / fps,
                        frames_indices=list(range(len(frames))),
                    )
                )
            else:
                content.append({"type": "text", "text": AUDIO_PLACEHOLDER})
            content.append({"type": "text", "text": "\n"})
        content.append({"type": "text", "text": USER_PROMPT_MARKER + prompt})

        options: dict[str, Any] = {"cap_pixels_per_frame": False}
        if metadata:
            options.update(video_metadata=metadata, fps=QWEN_VIDEO_FPS)
        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=options,
        )

        # Rebuild tail after "User Prompt:" so "\n" and prompt are tokenized separately (exact official match).
        tokenizer = self.processor.tokenizer
        ids = inputs["input_ids"][0].tolist()
        label = tokenizer.encode(USER_PROMPT_LABEL, add_special_tokens=False)
        separator = _find_subseq(ids, label) + len(label)
        end_marker = tokenizer.convert_tokens_to_ids("<|im_end|>")
        prompt_end = max((i for i in range(separator, len(ids)) if ids[i] == end_marker), default=len(ids))
        delimiter = tokenizer.encode("\n", add_special_tokens=False)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if len(prompt_ids) > MAX_PROMPT_TOKENS:
            raise ValueError(f"at most {MAX_PROMPT_TOKENS} prompt tokens are supported, got {len(prompt_ids)}")
        tail = delimiter + prompt_ids
        for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
            if key in inputs:
                old = inputs[key][0].tolist()
                fill = tail if key == "input_ids" else [int(key == "attention_mask")] * len(tail)
                inputs[key] = torch.tensor([old[:separator] + fill + old[prompt_end:]], dtype=inputs[key].dtype)
        return inputs, separator + len(delimiter)

    def _embed(self, inputs: dict) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.model is not None
        model = self.model
        ids_cpu = inputs["input_ids"]
        has_visual = ("pixel_values" in inputs) or ("pixel_values_videos" in inputs)

        if self.cpu_offload:
            embeds = model.get_input_embeddings()(ids_cpu).to(device=self.device, dtype=self.param_dtype)
            ids_dev = ids_cpu.to(self.device)
        else:
            ids_dev = ids_cpu.to(self.device)
            embeds = model.get_input_embeddings()(ids_dev)

        if not has_visual:
            return embeds, torch.arange(ids_dev.size(1), device=ids_dev.device)[None]

        with temporary_device_weights(model.visual, device=self.device, enabled=self.cpu_offload):
            for kind, key in (("image", "pixel_values"), ("video", "pixel_values_videos")):
                if key not in inputs:
                    continue
                grid_thw = inputs[f"{kind}_grid_thw"]
                sizes = grid_thw.prod(-1)
                slots = (ids_dev[0] == getattr(model.config, f"{kind}_token_id")).nonzero().squeeze(1).split((sizes // model.visual.spatial_merge_size**2).tolist())
                for pixels, grid, at in zip(inputs[key].split(sizes.tolist()), grid_thw.to(self.device).split(1), slots):
                    features = getattr(model, f"get_{kind}_features")(pixels.to(self.device), grid, return_dict=True)
                    embeds[0, at] = features.pooler_output[0].to(embeds.dtype)
        if self.cpu_offload:
            torch_device_module.empty_cache()

        positions = model.compute_3d_position_ids(
            input_ids=ids_dev,
            inputs_embeds=embeds,
            image_grid_thw=inputs["image_grid_thw"].to(self.device) if "image_grid_thw" in inputs else None,
            video_grid_thw=inputs["video_grid_thw"].to(self.device) if "video_grid_thw" in inputs else None,
            attention_mask=inputs["attention_mask"].to(self.device),
            mm_token_type_ids=inputs["mm_token_type_ids"].to(self.device),
        )
        return embeds, positions

    @torch.no_grad()
    def _encode_rank0(self, prompt: str, groups: list[dict]) -> torch.Tensor:
        assert self.model is not None
        lm = self.model.language_model
        inputs, prompt_start = self._inputs(prompt, groups)
        embeds, position_ids = self._embed(inputs)

        hidden_states = self._run_active_layers(lm, embeds, inputs["attention_mask"].to(self.device), position_ids)
        feature = hidden_states[0, prompt_start:].to(dtype=torch.bfloat16).contiguous()
        if not torch.isfinite(feature).all():
            raise ValueError("Magi2JointQwen35Encoder returned nonfinite features")
        return feature

    def encode_local(self, prompt: str, groups: list[dict]) -> torch.Tensor:
        """Return CPU features on the rank that prepares all media conditions."""
        return self._encode_rank0(prompt, groups).cpu()

    def encode(self, prompt: str, groups: list[dict] | None = None) -> torch.Tensor:
        """Encode prompt (+ optional multimodal reference groups) on rank 0 and broadcast `[L, 5120]` bf16."""
        return self._run_rank0_and_broadcast(lambda: self._encode_rank0(prompt, groups or []))
