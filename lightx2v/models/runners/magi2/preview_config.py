# SPDX-License-Identifier: Apache-2.0
"""Configuration loader and topology validator for legacy MAGI-2-preview."""

from __future__ import annotations

import os

from lightx2v.models.runners.magi2.config import _require_path, configure_expert_parallelism
from lightx2v.models.runners.magi2.request_spec import MAGI2_PREVIEW_COMMON
from lightx2v.utils.set_config import merge_config

MAGI2_NEGATIVE_PROMPT = (
    "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, "
    "static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, "
    "extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, "
    "fused fingers, still picture, messy background, three legs, many people in the background, "
    "walking backwards, low quality, worst quality, poor quality, noise, background noise, hiss, "
    "hum, buzz, crackle, static, compression artifacts, MP3 artifacts, digital clipping, distortion, "
    "muffled, muddy, unclear, echo, reverb, room echo, over-reverberated, hollow sound, distant, "
    "washed out, harsh, shrill, piercing, grating, tinny, thin sound, boomy, bass-heavy, flat EQ, "
    "over-compressed, abrupt cut, jarring transition, sudden silence, looping artifact, music, "
    "instrumental, sirens, alarms, crowd noise, unrelated sound effects, chaotic, disorganized, "
    "messy, cheap sound, emotionless, flat delivery, deadpan, lifeless, apathetic, robotic, "
    "mechanical, monotone, flat intonation, undynamic, boring, reading from a script, AI voice, "
    "synthetic, text-to-speech, TTS, insincere, fake emotion, exaggerated, overly dramatic, "
    "melodramatic, cheesy, cringey, hesitant, unconfident, tired, weak voice, stuttering, "
    "stammering, mumbling, slurred speech, mispronounced, bad articulation, lisp, vocal fry, "
    "creaky voice, mouth clicks, lip smacks, wet mouth sounds, heavy breathing, audible inhales, "
    "plosives, p-pops, coughing, clearing throat, sneezing, speaking too fast, rushed, speaking "
    "too slow, dragged out, unnatural pauses, awkward silence, choppy, disconnected, multiple "
    "speakers, two voices, background talking, out of tune, off-key, autotune artifacts"
)


def load_config(deployment_config: dict) -> dict:
    modules = "model_variant" in deployment_config
    if modules:
        if deployment_config["model_variant"] != "preview":
            raise ValueError("magi2-preview requires model_variant=preview")
        if (deployment_config.get("parallel") or {}).get("pp_size", 1) != 1:
            raise ValueError("MAGI-2 does not support pipeline parallelism")

    import torch.distributed as dist

    from lightx2v.models.networks.magi2.checkpoint_io import load_magi2_resized_meta, resolve_preview_arch_config

    model_path = deployment_config.get("model_path")
    if not model_path:
        raise ValueError("MAGI-2-preview requires model_path pointing to sand-ai/MAGI-2-preview")

    config = {
        "model_cls": "magi2" if modules else "magi2-preview",
        "load_refiner": True,
        "use_turbo_vae": True,
        "stage_offload": True,
        "vae_decode_parallel": True,
        "text_encoder_cpu_offload": True,
        "vae_cpu_offload": False,
        "text_encoder_skip_layer": 2,
        "text_encoder_max_length": 7000,
        "preview_flow_shift": 7.0,
        "refiner_flow_shift": 5.0,
        "refiner_renoise_index": 220,
        "enable_cfg": True,
        "use_compile": True,
        "warmup": True,
        "request_defaults": {
            "seed": 42,
            "negative_prompt": MAGI2_NEGATIVE_PROMPT,
            "size": [1088, 1920],
            **{name: arg.input_info_default for name, arg in MAGI2_PREVIEW_COMMON.items()},
        },
    }
    if modules:
        config.update(magi2_overlap_ep=True, magi2_resident_budget_gb=24.0, magi2_block_resident_gb=0.0)
    else:
        config.update(audio_sampling_rate=44100, cpu_offload_block_contiguous=False, pre_post_resident=True, first_block_resident=True)
    config = merge_config(config, deployment_config)

    # Validate component checkpoints required for the enabled stages.
    config["preview_ckpt"] = _require_path(
        config.get("preview_ckpt") or os.path.join(model_path, "preview"),
        "preview checkpoint",
    )
    config["text_encoder_ckpt"] = _require_path(
        config.get("text_encoder_ckpt") or os.path.join(model_path, "text_encoder"),
        "Qwen3.5 text_encoder",
    )
    config["video_vae_ckpt"] = _require_path(
        config.get("video_vae_ckpt") or os.path.join(model_path, "vae", "Wan2.2_VAE.pth"),
        "Wan2.2_VAE.pth",
    )
    config["audio_vae_ckpt"] = _require_path(
        config.get("audio_vae_ckpt") or os.path.join(model_path, "stable-audio-open-1.0"),
        "stable-audio-open-1.0",
    )
    if config.get("load_refiner", True):
        config["refiner_ckpt"] = _require_path(
            config.get("refiner_ckpt") or os.path.join(model_path, "refiner"),
            "refiner checkpoint",
        )
    if config.get("use_turbo_vae", True):
        config["turbo_vae_ckpt"] = _require_path(
            config.get("turbo_vae_ckpt") or os.path.join(model_path, "turbo_vae"),
            "turbo_vae checkpoint",
        )

    if modules:
        for key in ("arch_json", "arch_overrides"):
            if f"magi2_{key}" in config:
                config[key] = config[f"magi2_{key}"]
    preview_arch = resolve_preview_arch_config(config["preview_ckpt"], config)
    if "audio_latent_fps" not in deployment_config:
        resized_meta = load_magi2_resized_meta(config["preview_ckpt"], config)
        dp_meta = (resized_meta.get("evaluation_config") or {}).get("data_proxy_config") or {}
        if "audio_latent_fps" in dp_meta:
            config["audio_latent_fps"] = float(dp_meta["audio_latent_fps"])

    # Validate parallel geometry before constructing process groups / models.
    parallel = config.get("parallel") or {}
    cfg_p_size = int(parallel.get("cfg_p_size", 1))
    seq_p_size = int(parallel.get("seq_p_size", 1))
    tensor_p_size = int(parallel.get("tensor_p_size", 1))
    if seq_p_size < 1 or (modules and parallel.get("seq_p_attn_type", "ulysses") != "ulysses"):
        raise ValueError("MAGI-2 requires a positive seq_p_size and Ulysses attention")
    if tensor_p_size != 1:
        raise ValueError(f"MAGI-2-preview uses Ulysses SP + MoE EP and requires tensor_p_size=1, got {tensor_p_size}")
    if cfg_p_size not in (1, 2):
        raise ValueError(f"MAGI-2-preview supports cfg_p_size in (1, 2), got {cfg_p_size}")
    if cfg_p_size == 2 and not config.get("enable_cfg", True):
        raise ValueError("MAGI-2-preview cfg_p_size=2 requires enable_cfg=true")

    if modules:
        ep_size = int(config.get("ep_size", parallel.get("ep_size", seq_p_size)))
        if ep_size < 1 or seq_p_size % ep_size or preview_arch.moe_num_heads % ep_size:
            raise ValueError(f"MAGI-2 ep_size ({ep_size}) must divide seq_p_size ({seq_p_size}) and moe_num_heads ({preview_arch.moe_num_heads})")
        config["ep_size"] = ep_size
        if config["load_refiner"]:
            from lightx2v.models.networks.magi2.arch_config import Magi2RefinerArchConfig

            refiner = Magi2RefinerArchConfig()
            if refiner.num_attention_heads % seq_p_size or refiner.num_query_groups % seq_p_size:
                raise ValueError(f"MAGI-2 seq_p_size ({seq_p_size}) must divide Refiner attention heads ({refiner.num_attention_heads}) and query groups ({refiner.num_query_groups})")
    else:
        configure_expert_parallelism(config, seq_p_size, preview_arch.moe_num_heads)
    if preview_arch.num_attention_heads % seq_p_size != 0 or preview_arch.num_query_groups % seq_p_size != 0:
        raise ValueError(f"MAGI-2-preview seq_p_size ({seq_p_size}) must divide num_attention_heads ({preview_arch.num_attention_heads}) and num_query_groups ({preview_arch.num_query_groups})")

    if dist.is_initialized():
        world = dist.get_world_size()
        if cfg_p_size * seq_p_size != world:
            raise ValueError(f"MAGI-2-preview world_size ({world}) must equal cfg_p_size ({cfg_p_size}) * seq_p_size ({seq_p_size})")

    return config
