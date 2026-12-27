# SPDX-License-Identifier: Apache-2.0
"""Architecture configuration dataclasses for MAGI-2 DiTs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Magi2ArchConfig:
    num_layers: int = 40
    hidden_size: int = 6144
    num_stream: int = 4
    head_dim: int = 128
    num_heads_q: int = 64
    num_heads_kv: int = 8
    intermediate_size: int = 16384
    mm_layers: tuple[int, ...] = (0, 1, 38, 39)
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120

    # MoE heads split the projected width independently of the attention heads.
    num_heads: int = 16
    num_experts: int = 256
    top_k: int = 8
    route_scale: float = 5.16
    split_merge_intermediate_size: int = 8192
    expert_intermediate_size: int = 2048
    shared_expert_intermediate_size: int = 2048
    modality_specific_expert_intermediate_size: int = 2048
    moe_backend: str = "torch"
    moe_chunk_size: int = 0
    fused_ops: bool = False
    attention_backend: str = "auto"

    @property
    def residual_stream_dim(self) -> int:
        return self.num_stream * self.hidden_size

    @property
    def rope_bands(self) -> int:
        return self.hidden_size // self.num_heads_q // 8
