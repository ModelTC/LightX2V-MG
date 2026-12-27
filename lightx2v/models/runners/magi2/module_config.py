# SPDX-License-Identifier: Apache-2.0
"""Configuration loader and topology validator for MAGI-2."""

from __future__ import annotations

import os

from lightx2v.models.runners.magi2.preview_config import MAGI2_NEGATIVE_PROMPT
from lightx2v.models.runners.magi2.request_spec import MAGI2_PREVIEW_COMMON
from lightx2v.utils.set_config import merge_config


def _require_dir_or_file(path: str, label: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"MAGI-2 missing {label} at {path}")
    return path


def _load_base_config(deployment: dict) -> dict:
    root = deployment["model_path"]
    config = merge_config(
        {
            "model_cls": "magi2",
            "base_ckpt": os.path.join(root, "base"),
            "video_decoder": "turbo",
            "video_codec_options": {"crf": "17", "preset": "medium", "bf": "0"},
            "text_encoder_cpu_offload": True,
            "vae_cpu_offload": True,
            "cpu_offload": True,
            "offload_granularity": "block",
            "pin_cpu_memory": True,
            "enable_cfg": False,
            "use_compile": True,
            "warmup": True,
            "request_defaults": {"seed": 42, "size": [720, 1280]},
        },
        deployment,
    )
    if config["video_decoder"] not in ("turbo", "wan"):
        raise ValueError("MAGI-2 video_decoder must be turbo or wan")
    paths = {
        "base_ckpt": config["base_ckpt"],
        "text_encoder_ckpt": os.path.join(root, "text_encoder"),
        "video_vae_ckpt": os.path.join(root, "vae", "Wan2.2_VAE.pth"),
        "audio_vae_ckpt": os.path.join(root, "ear_vae"),
        "audio_latent_stats_path": os.path.join(config["base_ckpt"], "audio_latent_stats.safetensors"),
    }
    if config["video_decoder"] == "turbo":
        paths["turbo_vae_ckpt"] = os.path.join(root, "turbo_vae")
    for key, path in paths.items():
        config[key] = _require_dir_or_file(config.get(key) or path, key)

    parallel = config.get("parallel") or {}
    sp = parallel.get("seq_p_size", 1)
    if sp not in (1, 2, 4, 8) or parallel.get("seq_p_attn_type", "ulysses") != "ulysses" or config.get("ep_size", parallel.get("ep_size", sp)) != sp:
        raise ValueError("MAGI-2 uses the same Ulysses SP and EP group of 1, 2, 4 or 8 devices")
    if config.get("moe_backend", "torch") not in ("torch", "grouped"):
        raise ValueError("moe_backend must be torch or grouped")
    chunk = config.get("moe_chunk_size", 0)
    if type(chunk) is not int or chunk < 0:
        raise ValueError("moe_chunk_size must be a non-negative integer")
    pp = parallel.get("pp_size", 1)
    if type(pp) is not int or pp < 1:
        raise ValueError("pp_size must be a positive integer")
    if pp > 1 and config["cpu_offload"]:
        raise ValueError("MAGI-2 pipeline parallelism requires cpu_offload=false")
    if parallel.get("shard_linear") and (sp == 1 or config["cpu_offload"]):
        raise ValueError("shard_linear requires resident weights and seq_p_size > 1")
    devices = config.get("text_encoder_devices", 1)
    if type(devices) is not int or devices < 1:
        raise ValueError("text_encoder_devices must be a positive integer")
    if config.get("attention_backend", "auto") not in ("auto", "fused"):
        raise ValueError("attention_backend must be auto or fused")
    if devices > 1 and config["text_encoder_cpu_offload"]:
        raise ValueError("A distributed text encoder requires text_encoder_cpu_offload=false")
    if config["enable_cfg"] or parallel.get("cfg_p_size", 1) != 1 or parallel.get("tensor_p_size", 1) != 1:
        raise ValueError("MAGI-2 base does not use CFG or tensor parallelism")
    return config


def load_config(deployment_config: dict) -> dict:
    variant = deployment_config["model_variant"]
    if variant == "base":
        return _load_base_config(deployment_config)
    if variant != "preview":
        raise ValueError("MAGI-2 model_variant must be base or preview")
    if (deployment_config.get("parallel") or {}).get("pp_size", 1) != 1:
        raise ValueError("Pipeline parallelism requires model_variant=base")

    from lightx2v.models.networks.magi2.arch_config import Magi2RefinerArchConfig
    from lightx2v.models.networks.magi2.checkpoint_io import load_magi2_resized_meta, resolve_preview_arch_config

    model_path = deployment_config["model_path"]
    config = {
        "model_cls": "magi2",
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
        "magi2_overlap_ep": True,
        "magi2_resident_budget_gb": 24.0,
        "magi2_block_resident_gb": 0.0,
        "request_defaults": {
            "seed": 42,
            "negative_prompt": MAGI2_NEGATIVE_PROMPT,
            "size": [1088, 1920],
            **{name: arg.input_info_default for name, arg in MAGI2_PREVIEW_COMMON.items()},
        },
    }
    config = merge_config(config, deployment_config)

    # Validate component checkpoints required for the enabled stages.
    config["preview_ckpt"] = _require_dir_or_file(
        config.get("preview_ckpt") or os.path.join(model_path, "preview"),
        "preview checkpoint",
    )
    config["text_encoder_ckpt"] = _require_dir_or_file(
        config.get("text_encoder_ckpt") or os.path.join(model_path, "text_encoder"),
        "Qwen3.5 text_encoder",
    )
    config["video_vae_ckpt"] = _require_dir_or_file(
        config.get("video_vae_ckpt") or os.path.join(model_path, "vae", "Wan2.2_VAE.pth"),
        "Wan2.2_VAE.pth",
    )
    config["audio_vae_ckpt"] = _require_dir_or_file(
        config.get("audio_vae_ckpt") or os.path.join(model_path, "stable-audio-open-1.0"),
        "stable-audio-open-1.0",
    )
    if config.get("load_refiner", True):
        config["refiner_ckpt"] = _require_dir_or_file(
            config.get("refiner_ckpt") or os.path.join(model_path, "refiner"),
            "refiner checkpoint",
        )
    if config.get("use_turbo_vae", True):
        config["turbo_vae_ckpt"] = _require_dir_or_file(
            config.get("turbo_vae_ckpt") or os.path.join(model_path, "turbo_vae"),
            "turbo_vae checkpoint",
        )

    for key in ("arch_json", "arch_overrides"):
        if f"magi2_{key}" in config:
            config[key] = config[f"magi2_{key}"]
    preview_arch = resolve_preview_arch_config(config["preview_ckpt"], config)
    if "audio_latent_fps" not in deployment_config:
        resized_meta = load_magi2_resized_meta(config["preview_ckpt"], config)
        eval_meta = resized_meta.get("evaluation_config") or {}
        dp_meta = eval_meta.get("data_proxy_config") or {}
        if "audio_latent_fps" in dp_meta:
            config["audio_latent_fps"] = float(dp_meta["audio_latent_fps"])

    # Validate parallel geometry before constructing process groups / models.
    parallel = config.get("parallel") or {}
    cfg_p_size = int(parallel.get("cfg_p_size", 1))
    seq_p_size = int(parallel.get("seq_p_size", 1))
    tensor_p_size = int(parallel.get("tensor_p_size", 1))
    if seq_p_size < 1 or parallel.get("seq_p_attn_type", "ulysses") != "ulysses":
        raise ValueError("MAGI-2 requires a positive seq_p_size and Ulysses attention")
    if tensor_p_size != 1:
        raise ValueError(f"MAGI-2 uses Ulysses SP + MoE EP and requires tensor_p_size=1, got {tensor_p_size}")
    if cfg_p_size not in (1, 2):
        raise ValueError(f"MAGI-2 supports cfg_p_size in (1, 2), got {cfg_p_size}")
    if cfg_p_size == 2 and not config.get("enable_cfg", True):
        raise ValueError("MAGI-2 cfg_p_size=2 requires enable_cfg=true")

    ep_size = int(config.get("ep_size", parallel.get("ep_size", seq_p_size)))
    if ep_size < 1 or seq_p_size % ep_size != 0 or preview_arch.moe_num_heads % ep_size != 0:
        raise ValueError(f"MAGI-2 ep_size ({ep_size}) must divide seq_p_size ({seq_p_size}) and moe_num_heads ({preview_arch.moe_num_heads})")
    if preview_arch.num_attention_heads % seq_p_size != 0 or preview_arch.num_query_groups % seq_p_size != 0:
        raise ValueError(f"MAGI-2 seq_p_size ({seq_p_size}) must divide num_attention_heads ({preview_arch.num_attention_heads}) and num_query_groups ({preview_arch.num_query_groups})")
    config["ep_size"] = ep_size

    if config["load_refiner"]:
        refiner = Magi2RefinerArchConfig()
        if refiner.num_attention_heads % seq_p_size or refiner.num_query_groups % seq_p_size:
            raise ValueError(f"MAGI-2 seq_p_size ({seq_p_size}) must divide Refiner attention heads ({refiner.num_attention_heads}) and query groups ({refiner.num_query_groups})")

    return config
