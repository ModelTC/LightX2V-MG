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

"""MAGI-2 400B MoE base + MoE SR, W8A8, on 8 MTT S5000: the architecture and sampling settings, and the checkpoint
and model directories, which come from the environment (see ``scripts/run_magi2_s5000.sh``)."""

import os
from dataclasses import dataclass, field
from typing import Literal, Optional, Tuple

import torch

#: The one file of the Wan2.2-TI2V-5B directory MAGI-2 reads.
WAN_VAE_FILE = "Wan2.2_VAE.pth"

#: MagiAttention IndexSparse packs a window_dsa query tile with its KV group's heads into one 128-row tile.
INDEX_SPARSE_TILE_ROWS = 128


@dataclass
class EngineConfig:
    seed: int = 42
    # The base's per-EP-rank checkpoint directory (holding ep_size_8/).
    load: Optional[str] = None
    safetensor_save_dir: str = ""
    distributed_timeout_minutes: int = 35
    tp_size: int = 1
    pp_size: int = 1
    cp_size: int = 8
    ep_size: int = 8
    dp_size: int = 1
    # SimpleFSDP shards the base's dense weights over the world (dense_fsdp_size 0) and its experts over EP.
    enable_simple_fsdp: bool = True
    dense_fsdp_size: int = 0


@dataclass
class AttentionGatingConfig:
    enable: bool = True
    # None follows the model's params_dtype.
    gating_params_dtype: Optional[torch.dtype] = None


@dataclass
class AttentionSinksConfig:
    enable: bool = True
    sink_token_num: int = 1


@dataclass
class MHCConfig:
    enable: bool = True
    num_stream: int = 4
    alpha_init: float = 0.01
    use_legacy_sinkhorn_softmax: bool = True


@dataclass
class MoEConfig:
    num_experts: int = 256
    top_k: int = 6
    score_func: str = "sigmoid"
    route_norm: bool = True
    route_scale: float = 4.90
    core_mh_moe_backend: Literal["triton", "cutedsl"] = "triton"
    moe_layers: list = field(default_factory=lambda: list(range(2, 38)))
    expert_intermediate_size: int = 1280
    shared_expert_intermediate_size: int = 1280
    modality_specific_expert_intermediate_size: int = 1280
    num_heads: int = 12
    split_merge_intermediate_size: Optional[int] = None
    # None keeps separate W_gate / W_up; "gate_up_interleaved" stores them fused as W_upgate.
    up_gate_layout: Optional[Literal["gate_up_interleaved"]] = None


@dataclass
class TileIndexerConfig:
    """Per-layer learned key selector of window_dsa attention."""

    rank: int = 128
    hidden: int = 128
    # Storage multiplier of the projections; the checkpoint's ``lr_mult_saved`` buffer overrides it on load.
    lr_mult: float = 1.0


@dataclass
class ModelConfig:
    num_layers: int = 40
    hidden_size: int = 3072
    head_dim: int = 128
    num_heads_q: int = 24
    num_heads_kv: int = 24
    use_multimodal_rope: bool = False
    video_in_channels: int = 48
    audio_in_channels: int = 64
    text_in_channels: int = 5120
    params_dtype: torch.dtype = torch.bfloat16
    intermediate_factor: int = 4
    mm_layers: list = field(default_factory=lambda: [0, 1, 38, 39])
    layer_activation_types: dict = field(default_factory=dict)
    activation_type: str = "swiglu7"
    attn_softcap: float = -1.0
    attn_gating: AttentionGatingConfig = field(default_factory=AttentionGatingConfig)
    attn_sinks: AttentionSinksConfig = field(default_factory=AttentionSinksConfig)
    mhc_config: MHCConfig = field(default_factory=MHCConfig)
    moe_config: MoEConfig = field(default_factory=MoEConfig)
    # Set: window_dsa attention with a learned tile indexer in every layer; None: dense attention.
    tile_indexer_config: Optional[TileIndexerConfig] = None


@dataclass
class MoeSrModelConfig(ModelConfig):
    """The MoE SR: the MAGI-2 architecture with window_dsa attention in every layer."""

    tile_indexer_config: TileIndexerConfig = field(default_factory=TileIndexerConfig)


@dataclass
class WindowDSAConfig:
    """Layout of window_dsa attention; defaults are the MoE SR's.

    Each video query attends its own-stream 3D block window, the top-k of the other video keys chosen by the tile
    indexer, and every non-video token densely.
    """

    block_t_size: int = 8
    block_h_size: int = 8
    block_w_size: int = 8
    block_t_radius: int = 1
    block_h_radius: int = 1
    block_w_radius: int = 1
    # Latent frames per query tile; a tile is one window block cut along time.
    q_tile_t: int = 2
    # "shared": one top-k over every video key; "split": target keys and video-reference keys are separate pools.
    pool: Literal["shared", "split"] = "split"
    k: int = 8192
    k_video: int = 8192
    # -1 attends the reference keys densely (split pool without ref_image_dense).
    k_ref: int = -1
    k_ref_video: int = 8192
    # Reference images (and the LR stream when ref_lr="dense") are attended densely and never scored.
    ref_image_dense: bool = True
    # With ref_image_dense: the LR stream dense with the images (None = "dense") or in the reference pool.
    ref_lr: Optional[Literal["dense", "pool"]] = None
    lr_attn: Literal["window", "pool", "dense"] = "window"
    lr_window_radius: Tuple[int, int, int] = (0, 1, 1)
    # A target video of at most max(k_video + its smallest window, min_sparse_video_tokens) tokens is attended
    # densely, min_sparse_video_tokens defaulting to 4 k_video.
    dense_small_video: bool = False
    min_sparse_video_tokens: Optional[int] = None
    # Base only: the first dense_steps denoising steps attend densely, the later ones run window_dsa.
    dense_steps: int = 0

    @property
    def block_sizes(self) -> Tuple[int, int, int]:
        return (self.block_t_size, self.block_h_size, self.block_w_size)

    @property
    def block_radius(self) -> Tuple[int, int, int]:
        return (self.block_t_radius, self.block_h_radius, self.block_w_radius)


@dataclass
class DataProxyConfig:
    t_patch_size: int = 1
    patch_size: int = 1
    spatial_rope_interpolation: Literal["inter", "extra"] = "extra"
    add_time_token: bool = False
    time_channel_dim: int = 64
    audio_latent_fps: float = 43.066
    time_pos_fps: float = 5.0
    vae_first_latent_is_image: bool = True
    video_fps: float = 12.5
    video_latent_stride: float = 4.0
    use_multimodal_rope: bool = False
    # The base's window_dsa layout (with the model's tile_indexer_config); None: dense attention.
    window_dsa: Optional[WindowDSAConfig] = None


@dataclass
class MoeSrDataProxyConfig(DataProxyConfig):
    """The MoE SR's packing: the base latent as an LR token stream after the text, in window_dsa block order."""

    window_dsa: WindowDSAConfig = field(default_factory=WindowDSAConfig)
    # Stretch the main clip's time span to the audio frames its video would carry.
    main_duration_audio_term: bool = True


@dataclass
class EvaluationConfig:
    data_proxy_config: DataProxyConfig = field(default_factory=DataProxyConfig)
    shift: float = 7.0
    audio_shift: float = 3.0
    # Wan2.2-TI2V-5B (its VAE), Qwen3.5-27B, EAR-VAE and TurboVAE.
    model_path: str = ""
    txt_model_path: str = ""
    audio_vae_model_path: str = ""
    student_config: str = ""
    student_ckpt: str = ""
    vae_stride: Tuple[int, int, int] = (4, 16, 16)
    z_dim: int = 48
    sr_model_path: str = ""
    sr_vae_stride: Tuple[int, int, int] = (4, 16, 16)
    sr_patch_size: Tuple[int, int, int] = (1, 1, 1)
    sr_shift: float = 5.0
    sr_moe_data_proxy_config: MoeSrDataProxyConfig = field(default_factory=MoeSrDataProxyConfig)
    # torch file {"same": [n, C], "double": [n, C]}: the pre-encoded fps-mode tag, the MoE SR's whole text.
    sr_fps_tag_path: str = ""
    sr_seed: int = 42
    sr_num_inference_steps: int = 2
    sr_safetensor_save_dir: str = ""


@dataclass
class Magi2Config:
    engine_config: EngineConfig
    arch_config: ModelConfig
    sr_moe_arch_config: MoeSrModelConfig
    evaluation_config: EvaluationConfig


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"{name} is not set; see scripts/run_magi2_s5000.sh")
    return value


def magi2_config() -> Magi2Config:
    """The MAGI-2 W8A8 S5000 configuration, its paths read from the MAGI2_* environment variables.

    MAGI2_DEV_BF16=1 is the released bf16 checkpoint instead (see model/magi2/dev_bf16.py): 720p 25 fps
    base-only (no MoE SR), dense attention (the release has no tile indexer), decoded by its own TurboVAE.
    """
    dev_bf16 = os.environ.get("MAGI2_DEV_BF16", "0") == "1"
    base_ckpt = _env("MAGI2_BASE_CKPT")
    sr_ckpt = os.environ.get("MAGI2_SR_CKPT", "") if dev_bf16 else _env("MAGI2_SR_CKPT")
    moe_layers = list(range(2, 38))
    base = ModelConfig(
        hidden_size=6144,
        num_heads_q=64,
        num_heads_kv=8,
        use_multimodal_rope=True,
        attn_gating=AttentionGatingConfig(gating_params_dtype=torch.float32),
        mhc_config=MHCConfig(use_legacy_sinkhorn_softmax=False),
        moe_config=MoEConfig(
            top_k=8,
            route_scale=5.16,
            moe_layers=moe_layers,
            expert_intermediate_size=2048,
            shared_expert_intermediate_size=2048,
            modality_specific_expert_intermediate_size=2048,
            num_heads=16,
            core_mh_moe_backend="cutedsl",
            split_merge_intermediate_size=8192,
            up_gate_layout="gate_up_interleaved",
        ),
        tile_indexer_config=None if dev_bf16 else TileIndexerConfig(lr_mult=20.0),
    )
    sr = MoeSrModelConfig(moe_config=MoEConfig(moe_layers=moe_layers))
    evaluation = EvaluationConfig(
        data_proxy_config=DataProxyConfig(
            use_multimodal_rope=True,
            video_fps=25.0 if dev_bf16 else 12.5,
            window_dsa=None
            if dev_bf16
            else WindowDSAConfig(
                block_t_size=8, block_h_size=4, block_w_size=4, q_tile_t=1, dense_small_video=True, dense_steps=4
            ),
        ),
        model_path=_env("MAGI2_WAN_VAE_ROOT"),
        txt_model_path=_env("MAGI2_TEXT_ENCODER_ROOT"),
        audio_vae_model_path=_env("MAGI2_EAR_VAE_ROOT"),
        student_config=_env("MAGI2_TURBO_VAE_CONFIG"),
        student_ckpt=_env("MAGI2_TURBO_VAE_CKPT"),
        sr_model_path=sr_ckpt,
        sr_moe_data_proxy_config=MoeSrDataProxyConfig(
            audio_latent_fps=25.0, window_dsa=WindowDSAConfig(ref_lr="dense")
        ),
        sr_fps_tag_path=os.environ.get("MAGI2_SR_FPS_TAGS", "") if dev_bf16 else _env("MAGI2_SR_FPS_TAGS"),
        sr_safetensor_save_dir=sr_ckpt,
    )
    engine = EngineConfig(load=base_ckpt, safetensor_save_dir=base_ckpt)
    # Several nodes: CP over every rank (MAGI2_CP_SIZE=16 on two nodes) with the dense weights sharded inside a node
    # (MAGI2_DENSE_FSDP_SIZE=8), as the online deployment runs; one node keeps the defaults (CP 8, dense FSDP = world).
    engine.cp_size = int(os.environ.get("MAGI2_CP_SIZE", engine.cp_size))
    engine.dense_fsdp_size = int(os.environ.get("MAGI2_DENSE_FSDP_SIZE", engine.dense_fsdp_size))
    return Magi2Config(engine, base, sr, evaluation)
