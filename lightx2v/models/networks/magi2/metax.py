# SPDX-License-Identifier: Apache-2.0
"""Configuration checks and MoE execution helpers for MAGI-2 on MetaX."""

from __future__ import annotations

import math
import os

import torch


def validate_metax(config: dict, arch, sp_size: int) -> bool:
    """Return whether to split the SP group into two rows sharing KV heads."""
    parallel = config.get("parallel") or {}
    mesh = parallel.get("ep_use_attn_mesh", False)
    if not isinstance(mesh, bool):
        raise ValueError("parallel.ep_use_attn_mesh must be a boolean")
    for name in ("offload_sync_after_block", "vae_use_compile"):
        if name in config and not isinstance(config[name], bool):
            raise ValueError(f"{name} must be a boolean")
    attn = config["attn_type"] == "metax_flash_attn2"
    moe = config.get("moe_backend") == "metax_mctlass_moe"
    paired = attn and sp_size == 2 * arch.num_query_groups
    if mesh and (not paired or parallel.get("ep_size") != sp_size):
        raise ValueError("parallel.ep_use_attn_mesh needs paired MetaX attention with EP equal to SP")
    if mesh and (parallel.get("ep_chunk_size") or parallel.get("ep_quant_scheme")):
        raise ValueError("Two-stage EP requires unchunked, unquantized communication")
    if attn and parallel.get("seq_p_quant_scheme"):
        raise ValueError("MetaX FA2 requires unquantized SP communication")
    if moe and (parallel.get("ep_size") != arch.moe_num_heads or config.get("dit_quantized")):
        raise ValueError("metax_mctlass_moe requires BF16 and one expert head per rank")
    if config.get("magi2_slot_graph") and (moe or attn or config.get("offload_sync_after_block") or config.get("dense_weight_sharding")):
        raise ValueError("magi2_slot_graph does not support MetaX, block synchronization or dense sharding")
    return paired


def validate_metax_moe_inputs(tokens: torch.Tensor, w13: torch.Tensor, w2: torch.Tensor, top_k: int, score_func: str, num_heads: int, num_experts: int) -> None:
    """Check the local MAGI-2 expert shard before dispatching to MCTlass."""
    # The grouped GEMMs consume the weights directly, without casting, copying or repacking them.
    if not tokens.is_cuda or w13.device != tokens.device or w2.device != tokens.device:
        raise ValueError("metax_mctlass_moe requires tokens, W13 and W2 on the same CUDA device")
    if not (tokens.dtype == w13.dtype == w2.dtype == torch.bfloat16):
        raise ValueError("metax_mctlass_moe requires BF16 tokens, W13 and W2")
    if not w13.is_contiguous() or not w2.is_contiguous():
        raise ValueError("metax_mctlass_moe requires contiguous W13 and W2 weights")

    # The MetaX router uses sigmoid scores and processes only head zero of each EP shard.
    if score_func != "sigmoid" or num_heads != 1:
        raise ValueError(f"metax_mctlass_moe requires sigmoid routing and one local head, got {score_func=} and {num_heads=}")
    # Limit this path to the validated MAGI-2 layout. Each of the 16 MoE heads owns 8192 / 16 channels.
    if num_experts != 256 or top_k != 8:
        raise ValueError(f"metax_mctlass_moe requires 256 experts and top_k=8, got {num_experts=} and {top_k=}")
    if tokens.shape[1:] != (1, 512):
        raise ValueError(f"metax_mctlass_moe expects tokens shaped [T, 1, 512], got {tuple(tokens.shape)}")
    # W13 interleaves two 2048-wide Gate/Up projections. W2 maps the SwiGLU result back to 512 channels.
    if w13.shape != (num_experts, 4096, 512) or w2.shape != (num_experts, 512, 2048):
        raise ValueError(f"metax_mctlass_moe expects W13 [256, 4096, 512] and W2 [256, 512, 2048], got {tuple(w13.shape)} and {tuple(w2.shape)}")


def metax_moe_chunk_size(w13: torch.Tensor, top_k: int) -> int:
    """Budget the unfused Gate/Up tensor [tokens, top_k, 2 * intermediate_size]."""
    bytes_per_token = top_k * w13.shape[1] * w13.element_size()
    try:
        max_bytes = float(os.environ.get("MAGI2_MOE_MAX_H_GB", "0.5")) * (1024**3)
    except ValueError as exc:
        raise ValueError("MAGI2_MOE_MAX_H_GB must be a number in GiB") from exc
    if not math.isfinite(max_bytes) or max_bytes < bytes_per_token:
        raise ValueError(f"MAGI2_MOE_MAX_H_GB must be finite and fit at least one Gate/Up row ({bytes_per_token} bytes)")
    return int(max_bytes) // bytes_per_token
