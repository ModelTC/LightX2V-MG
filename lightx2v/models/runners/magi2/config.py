# SPDX-License-Identifier: Apache-2.0
"""Configuration loader and topology validator for official single-stage MAGI-2."""

from __future__ import annotations

import json
import os

from loguru import logger

from lightx2v.models.networks.magi2.output_spec import MAGI2_AUDIO_LATENT_FPS, MAGI2_FPS
from lightx2v.utils.set_config import merge_config


def _require_path(path: str, label: str) -> str:
    if not os.path.exists(path):
        raise FileNotFoundError(f"MAGI-2 missing {label} at {path}")
    return path


def configure_expert_parallelism(config: dict, seq_p_size: int, moe_num_heads: int) -> None:
    quant_keys = ("seq_p_quant_scheme", "ep_quant_scheme")
    for key in ("ep_size", "overlap_ep", "ep_chunk_size", "sp_head_chunk", *quant_keys):
        if key in config:
            raise ValueError(f"Move {key} to parallel.{key} in the MAGI-2 configuration")

    parallel = config.get("parallel")
    if not parallel:
        return

    for key in quant_keys:
        if parallel.get(key) not in (None, "fp8", "fp4"):
            raise ValueError(f"Unsupported parallel.{key}={parallel[key]!r}, expected 'fp8' or 'fp4'")

    if parallel.get("ep_chunk_size") is not None and parallel["ep_chunk_size"] < 1:
        raise ValueError("parallel.ep_chunk_size must be positive")

    ep_size = int(parallel.get("ep_size", seq_p_size))
    if ep_size < 1 or seq_p_size % ep_size != 0 or moe_num_heads % ep_size != 0:
        raise ValueError(f"parallel.ep_size ({ep_size}) must divide parallel.seq_p_size ({seq_p_size}) and moe_num_heads ({moe_num_heads})")
    parallel["ep_size"] = ep_size
    parallel.setdefault("overlap_ep", True)


def _normalize_quant_scheme(scheme: str | None) -> str | None:
    # Legacy full-range E4M3 checkpoints use the same per-channel scales.
    return "fp8-triton" if scheme == "fp8-sgl" else scheme


_RAINFUSION_DEFAULTS = {
    "pool_size": 128,
    "sparsity": 0.8,
    "precision": "bf16",
    "inner_precise": 4,
    "bsa_backend": "cann",
    "protect_first_frame": True,
}


def _validate_rainfusion_setting(setting: dict | None) -> dict:
    """Validate/complete MAGI-2 RainFusion (MindIE-SD rf_v3) attention settings."""
    if setting is None:
        setting = {}
    if not isinstance(setting, dict):
        raise ValueError("MAGI-2 rainfusion_attn_setting must be a JSON object")
    unknown = sorted(set(setting) - set(_RAINFUSION_DEFAULTS))
    if unknown:
        raise ValueError(f"Unsupported rainfusion_attn_setting key(s) {unknown}; allowed: {sorted(_RAINFUSION_DEFAULTS)}")
    out = dict(_RAINFUSION_DEFAULTS)
    out.update(setting)
    if out["pool_size"] != 128:
        raise ValueError(f"rainfusion_attn_setting.pool_size supports 128 only, got {out['pool_size']!r}")
    sparsity = out["sparsity"]
    if isinstance(sparsity, bool) or not isinstance(sparsity, (int, float)) or not 0.0 <= float(sparsity) < 1.0:
        raise ValueError(f"rainfusion_attn_setting.sparsity must be a number in [0, 1), got {sparsity!r}")
    out["sparsity"] = float(sparsity)
    precision = out["precision"]
    if not isinstance(precision, str) or precision.lower() not in ("bf16", "fp16", "fp8", "mix"):
        raise ValueError(
            "rainfusion_attn_setting.precision must be 'bf16', 'fp16', 'fp8' "
            "(8-bit QKV attention kernel via MindIE-SD RF-v3 BSA) or 'mix' "
            "(EQBSA QMode1: per-block INT8 Q/K + per-channel FP8 V with fused "
            "learnable_sink); 'mxfp8'/'mxfp4' are not available in this integration, got "
            f"{precision!r}"
        )
    out["precision"] = precision.lower()
    if out["inner_precise"] != 4 or isinstance(out["inner_precise"], bool):
        raise ValueError(f"rainfusion_attn_setting.inner_precise must be 4 on Ascend A5 (rf_v3), got {out['inner_precise']!r}")
    if out["precision"] == "mix":
        if out["bsa_backend"] != "eagle":
            raise ValueError("rainfusion_attn_setting.bsa_backend must be 'eagle' when precision is 'mix' (EQBSA)")
    elif out["bsa_backend"] != "cann":
        raise ValueError("rainfusion_attn_setting.bsa_backend must be 'cann' unless precision is 'mix' (EQBSA)")
    if not isinstance(out["protect_first_frame"], bool):
        raise ValueError("rainfusion_attn_setting.protect_first_frame must be a boolean")
    return out


def load_config(deployment_config: dict) -> dict:
    import torch.distributed as dist

    from lightx2v.models.networks.magi2.checkpoint_io import resolve_magi2_arch_config
    from lightx2v_platform.ops.magi2 import configure

    model_path = deployment_config.get("model_path")
    if not model_path:
        raise ValueError("MAGI-2 requires model_path pointing to sand-ai/MAGI-2 (or MAGI-2-Dev)")

    config = {
        "model_cls": "magi2",
        "magi2_moe_backend": "native",
        "attn_type": "flash_attn3",
        "sage2_load_balance": True,
        "use_turbo_vae": True,
        "vae_decode_parallel": True,
        "text_encoder_cpu_offload": True,
        "vae_cpu_offload": True,
        "cpu_offload": False,
        "offload_granularity": "block",
        "cpu_offload_block_contiguous": False,
        "pre_post_resident": True,
        "first_block_resident": True,
        "pin_cpu_weights": True,
        "magi2_fast_load": False,
        "use_compile": True,
        "warmup": True,
        "enable_cfg": False,
        "audio_latent_fps": MAGI2_AUDIO_LATENT_FPS,
        "time_pos_fps": 5.0,
        "request_defaults": {
            "seed": 42,
            "seconds": 10.0,
            "resolution": "720p",
            "fps": MAGI2_FPS,
            "aspect_ratio": "16:9",
            "size": [],
            "infer_steps": 16,
            "video_shift": 7.0,
            "audio_shift": 3.0,
            "generate_audio": True,
            "video_decoder": "turbo",
            "reference_groups": [],
        },
    }
    config = merge_config(config, deployment_config)
    if config.get("magi2_slot_graph"):
        if not config["use_compile"] or config.get("compile_backend", "default") != "default" or not config.get("magi2_fullgraph"):
            raise ValueError("magi2_slot_graph requires use_compile, magi2_fullgraph and the default backend")
        if not config["cpu_offload"] or config["offload_granularity"] != "block" or config.get("offload_resident_blocks") != 0:
            raise ValueError("magi2_slot_graph requires block CPU offload with offload_resident_blocks=0")
        if config.get("compile_options", {}).get("triton.cudagraphs"):
            raise ValueError("Disable Inductor CUDA graphs when capturing MAGI-2 offload slots")
        config["use_cuda_graph"] = True  # Configure NCCL graph support before group initialization.
    attention_backends = ("flash_attn3", "sage_attn2", "sage_attn2_triton", "sage_attn2_sparse", "flashinfer_nvfp4", "rainfusion")
    attn_aliases = {
        "rainfusion_attn": "rainfusion",
        "mindie_rainfusion": "rainfusion",
        "rf_v3": "rainfusion",
    }
    raw_attn_type = config["attn_type"]
    if isinstance(raw_attn_type, str):
        raw_attn_type = attn_aliases.get(raw_attn_type, raw_attn_type)
        config["attn_type"] = raw_attn_type
    if config["attn_type"] not in attention_backends:
        raise ValueError(f"MAGI-2 attn_type must be one of {attention_backends}, got {raw_attn_type!r}")

    if config["attn_type"] == "rainfusion":
        config["rainfusion_attn_setting"] = _validate_rainfusion_setting(config.get("rainfusion_attn_setting"))
        if config.get("magi2_slot_graph"):
            raise ValueError("MAGI-2 attn_type='rainfusion' does not support magi2_slot_graph")

    attn_quant_scheme = config.get("attn_quant_scheme")
    if attn_quant_scheme is not None and attn_quant_scheme not in ("Default", "mxfp8-npu"):
        raise ValueError(
            f"MAGI-2 attn_quant_scheme supports None/'Default' (BF16 QKV/O projections) or 'mxfp8-npu' (online W8A8 MXFP8 QKV/O projections from the BF16 checkpoint), got {attn_quant_scheme!r}"
        )
    if attn_quant_scheme == "mxfp8-npu":
        if config.get("lazy_load", False):
            raise ValueError("MAGI-2 attn_quant_scheme='mxfp8-npu' requires lazy_load=false")
        if config.get("cpu_offload", False) and config.get("offload_granularity", "block") != "block":
            raise ValueError("MAGI-2 attn_quant_scheme='mxfp8-npu' supports only block-granularity CPU offload (offload_granularity='block')")
    attn_offline_ckpt = config.get("magi2_attn_quant_ckpt")
    if attn_offline_ckpt is not None:
        if not isinstance(attn_offline_ckpt, str) or not attn_offline_ckpt.strip():
            raise ValueError("magi2_attn_quant_ckpt must be a non-empty directory path string or null")
        if attn_quant_scheme != "mxfp8-npu":
            raise ValueError("magi2_attn_quant_ckpt (offline msModelSlim MXFP8 attention projections) requires attn_quant_scheme='mxfp8-npu'")
        if config.get("cpu_offload_block_contiguous", False):
            raise ValueError("magi2_attn_quant_ckpt does not support cpu_offload_block_contiguous")

    if not isinstance(config["sage2_load_balance"], bool):
        raise ValueError("MAGI-2 sage2_load_balance must be a boolean")

    if config["attn_type"] == "sage_attn2_sparse":
        sparsity = config.get("sage2_sparsity", 0.8)
        if type(sparsity) not in (float, int) or not (sparsity == 0 or 0.5 <= sparsity <= 0.95):
            raise ValueError("MAGI-2 sage2_sparsity must be in [0.50, 0.95] or zero for a full-attention check")
        config["sage2_sparsity"] = float(sparsity)
        # Sparse block selections are local to each SP rank.
        if deployment_config.get("sage2_load_balance") and os.environ.get("RANK", "0") == "0":
            logger.warning("[magi2] sage_attn2_sparse does not support sage2_load_balance=True. Using sage2_load_balance=False.")
        config["sage2_load_balance"] = False

    if config["attn_type"] in ("sage_attn2", "sage_attn2_triton", "sage_attn2_sparse", "flashinfer_nvfp4"):
        config.setdefault("token_chunk_size", 32768)
        config.setdefault("share_moe_input_quant", True)

    # Resolve component checkpoints (official directory layout with explicit per-component overrides).
    config["base_ckpt"] = _require_path(
        config.get("base_ckpt") or os.path.join(model_path, "base"),
        "MAGI-2 base DiT checkpoint",
    )
    config["audio_latent_stats_path"] = config.get("audio_latent_stats_path") or os.path.join(config["base_ckpt"], "audio_latent_stats.safetensors")
    config["text_encoder_ckpt"] = _require_path(
        config.get("text_encoder_ckpt") or os.path.join(model_path, "text_encoder"),
        "Qwen3.5-27B text_encoder",
    )
    config["video_vae_ckpt"] = _require_path(
        config.get("video_vae_ckpt") or os.path.join(model_path, "vae", "Wan2.2_VAE.pth"),
        "Wan2.2_VAE.pth",
    )
    config["audio_vae_ckpt"] = config.get("audio_vae_ckpt") or os.path.join(model_path, "ear_vae")
    req_defaults = config["request_defaults"]
    if config.get("use_turbo_vae", True) or req_defaults.get("video_decoder", "turbo") == "turbo":
        config["use_turbo_vae"] = True
        config["turbo_vae_ckpt"] = _require_path(
            config.get("turbo_vae_ckpt") or os.path.join(model_path, "turbo_vae"),
            "turbo_vae checkpoint",
        )

    # A quantized directory must not silently load as BF16 without its scales.
    for component, path_key in (("dit", "base_ckpt"), ("text_encoder", "text_encoder_ckpt")):
        scheme_key = f"{component}_quant_scheme"
        if scheme_key in config:
            config[scheme_key] = _normalize_quant_scheme(config[scheme_key])
        index = os.path.join(config[path_key], "model.safetensors.index.json")
        if not os.path.isfile(index):
            continue
        with open(index, encoding="utf-8") as f:
            metadata = json.load(f).get("metadata", {})
        scheme = _normalize_quant_scheme(metadata.get("quant_scheme"))
        if scheme == "fp8-f16-accum":
            from lightx2v.common.checkpoint.quantized import ACTIVATION_QMAX, WEIGHT_QMAX
            from lightx2v.common.ops.mm.fp8_f16_accum import fp8_f16_accum_mm_unavailable_reason

            if (metadata.get("weight_qmax"), metadata.get("activation_qmax")) != (WEIGHT_QMAX, ACTIVATION_QMAX):
                raise ValueError(f"Expected reduced-range MAGI-2 FP8 weights at {index}")
            if reason := fp8_f16_accum_mm_unavailable_reason():
                raise RuntimeError(reason)
            config[f"{component}_fp8_activation_qmax"] = ACTIVATION_QMAX
        elif scheme not in (None, "fp8-triton"):
            raise ValueError(f"Unsupported MAGI-2 {component} quantization scheme {scheme!r}")
        configured = config.get(scheme_key)
        if configured not in (None, "Default", scheme) or config.get(f"{component}_quantized", bool(scheme)) != bool(scheme):
            raise ValueError(f"{component} quantization settings do not match {index} (scheme={scheme!r})")
        if scheme:
            config[scheme_key] = scheme
            config[f"{component}_quantized"] = True

    configure(config)
    arch = resolve_magi2_arch_config(config["base_ckpt"], config)

    moe_backend = config.get("magi2_moe_backend", "native")
    if moe_backend not in ("native", "mindie_fused", "mindie_fused_bf16", "mindie_fused_w8a8"):
        raise ValueError(f"magi2_moe_backend must be 'native', 'mindie_fused', 'mindie_fused_bf16' or 'mindie_fused_w8a8', got {moe_backend!r}")
    if moe_backend != "native":
        from lightx2v.models.networks.magi2.mindie_fused_mhmoe import validate_mindie_official_arch

        validate_mindie_official_arch(arch)
        if moe_backend == "mindie_fused" and config.get("cpu_offload", False):
            raise ValueError(f"magi2_moe_backend={moe_backend!r} currently requires cpu_offload=false (MindIE weights stay resident)")
        if moe_backend in ("mindie_fused_bf16", "mindie_fused_w8a8") and config.get("cpu_offload", False):
            if config.get("offload_granularity", "block") != "block":
                raise ValueError(f"magi2_moe_backend={moe_backend!r} cpu_offload requires offload_granularity='block'")
        if config.get("cpu_offload_block_contiguous", False):
            raise ValueError(f"magi2_moe_backend={moe_backend!r} does not support cpu_offload_block_contiguous")
        offline_ckpt = config.get("magi2_moe_quant_ckpt")
        if offline_ckpt is not None:
            if not isinstance(offline_ckpt, str) or not offline_ckpt.strip():
                raise ValueError("magi2_moe_quant_ckpt must be a non-empty directory path string or null")
            if moe_backend not in ("mindie_fused", "mindie_fused_w8a8"):
                raise ValueError(
                    f"magi2_moe_quant_ckpt (offline msModelSlim quantized checkpoint) is only supported with magi2_moe_backend in ('mindie_fused', 'mindie_fused_w8a8'), got {moe_backend!r}"
                )
            config["magi2_moe_quant_ckpt"] = offline_ckpt.rstrip("/")

    # Validate parallel topology (official MAGI-2 has no CFG; all GPUs run Ulysses SP + MoE EP).
    parallel = config.get("parallel") or {}
    cfg_p_size = int(parallel.get("cfg_p_size", 1))
    seq_p_size = int(parallel.get("seq_p_size", 1))
    tensor_p_size = int(parallel.get("tensor_p_size", 1))
    if tensor_p_size != 1:
        raise ValueError(f"MAGI-2 uses Ulysses SP + MoE EP and requires tensor_p_size=1, got {tensor_p_size}")
    if cfg_p_size != 1:
        raise ValueError(f"Official MAGI-2 does not use classifier-free guidance and requires cfg_p_size=1, got {cfg_p_size}")

    if config["attn_type"] == "sage_attn2_sparse" and seq_p_size != 8:
        raise ValueError("MAGI-2 sage_attn2_sparse requires parallel.seq_p_size=8")

    configure_expert_parallelism(config, seq_p_size, arch.moe_num_heads)
    if arch.num_attention_heads % seq_p_size != 0 or arch.num_query_groups % seq_p_size != 0:
        raise ValueError(f"MAGI-2 seq_p_size ({seq_p_size}) must divide num_attention_heads ({arch.num_attention_heads}) and num_query_groups ({arch.num_query_groups})")

    chunk = parallel.get("sp_head_chunk", 0)
    if type(chunk) is not int or chunk < 0 or (chunk and (seq_p_size != arch.num_query_groups or arch.num_attention_heads % (seq_p_size * chunk))):
        raise ValueError("parallel.sp_head_chunk needs one KV head per rank and must divide the local query head count")
    divisors = config.get("nvfp4_attn_scale_divisors")
    if divisors is not None:
        allowed = (4, 4.5, 5, 5.5, 6, 6.5, 7)
        if not isinstance(divisors, list) or not divisors or any(d not in allowed for d in divisors) or len(set(divisors)) != len(divisors):
            raise ValueError(f"nvfp4_attn_scale_divisors must be a nonempty list of unique values from {allowed}")
    if (chunk or divisors is not None) and config["attn_type"] != "flashinfer_nvfp4":
        raise ValueError("SP head pipelining and NVFP4 attention options require flashinfer_nvfp4")

    if dist.is_initialized():
        world = dist.get_world_size()
        if seq_p_size != world:
            raise ValueError(f"MAGI-2 world_size ({world}) must equal seq_p_size ({seq_p_size})")

    return config
