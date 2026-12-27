# SPDX-License-Identifier: Apache-2.0
"""MAGI-2 Preview MoE DiT wrapper with native SP/EP, torch.compile, and CPU offload."""

from __future__ import annotations

from itertools import chain

import torch
import torch.distributed as dist
from torch import nn

from lightx2v.models.networks.magi2.arch_config import Magi2PreviewArchConfig
from lightx2v.models.networks.magi2.modules.base_model import Magi2DiTBase
from lightx2v.models.networks.magi2.modules.layers import Magi2PostAdapter, Magi2PreAdapter, Magi2PreviewBlock
from lightx2v.models.networks.magi2.packing import (
    Magi2SegmentLayout,
    gather_packed_rows,
    local_row_range,
    pad_local_rows,
)

from ..checkpoint_io import Magi2ExpertShard, check_magi2_preview_arch, is_preview_fp32_key, resolve_preview_arch_config
from .loader import load_dit_weights_from_dir


class Magi2PreviewModel(Magi2DiTBase):
    """40-layer multi-head MoE + 4-stream mHC DiT for MAGI-2 Stage 1 generation."""

    def __init__(
        self,
        *,
        checkpoint_dir: str,
        config: dict,
        arch_config: Magi2PreviewArchConfig | None = None,
        device: torch.device,
        param_dtype: torch.dtype = torch.bfloat16,
        sp_group: dist.ProcessGroup | None = None,
        ep_group: dist.ProcessGroup | None = None,
        initially_on_cpu: bool | None = None,
    ) -> None:
        super().__init__()
        self.arch_config = arch_config or resolve_preview_arch_config(checkpoint_dir, config)
        self.param_dtype = param_dtype
        self.ep_group = ep_group
        overlap_ep = bool(config.get("magi2_overlap_ep", True))

        check_magi2_preview_arch(self.arch_config, checkpoint_dir)

        shard = Magi2ExpertShard.from_group(
            ep_group=ep_group,
            num_heads=self.arch_config.moe_num_heads,
            num_experts=self.arch_config.moe_num_experts,
        )

        with torch.device("meta"):
            self.pre_adapter = Magi2PreAdapter(self.arch_config)
            self.blocks = nn.ModuleList(
                [
                    Magi2PreviewBlock(
                        self.arch_config,
                        layer_idx=layer_idx,
                        sp_group=sp_group,
                        ep_group=ep_group,
                        overlap_ep=overlap_ep,
                    )
                    for layer_idx in range(self.arch_config.num_layers)
                ]
            )
            self.post_adapter = Magi2PostAdapter(self.arch_config)

        cpu_offload = bool(config.get("cpu_offload", False))
        offload_granularity = config.get("offload_granularity", "model") if cpu_offload else "resident"
        block_resident_gb = float(config.get("magi2_block_resident_gb", 0.0)) if (cpu_offload and offload_granularity == "block") else 0.0
        resident_blocks: frozenset[int] = frozenset()
        adapters_on_device = False

        if block_resident_gb > 0.0:
            adapter_bytes, block_bytes = self._weight_sizes(param_dtype)
            resident_blocks, adapters_on_device = self._select_block_offload_residency(block_resident_gb, adapter_bytes, block_bytes)

        if initially_on_cpu is None:
            initially_on_cpu = cpu_offload and not (adapters_on_device and len(resident_blocks) == len(self.blocks))
        use_hybrid = cpu_offload and offload_granularity == "block" and (adapters_on_device or bool(resident_blocks))
        pin_cpu_weights = bool(config.get("magi2_pin_cpu_weights", not use_hybrid))
        load_device = device if (not initially_on_cpu or use_hybrid) else torch.device("cpu")

        if block_resident_gb > 0.0:
            self._log_block_offload_plan(block_resident_gb, adapter_bytes if adapters_on_device else 0, block_bytes, resident_blocks, pin_cpu_weights=pin_cpu_weights)

        load_dit_weights_from_dir(
            self,
            checkpoint_dir=checkpoint_dir,
            is_preview=True,
            shard=shard,
            param_dtype=param_dtype,
            device=load_device,
            pin_cpu=cpu_offload and (initially_on_cpu or use_hybrid) and pin_cpu_weights,
            max_workers=int(config.get("magi2_load_workers", 8)),
            resident_block_indices=resident_blocks if use_hybrid else None,
            adapters_on_device=adapters_on_device if use_hybrid else None,
        )
        stage_offload_names = self._select_stage_offload_names(config) if (config.get("stage_offload", False) and not cpu_offload) else None
        self.init_residency(
            config=config,
            arch_config=self.arch_config,
            device=device,
            sp_group=sp_group,
            initially_on_cpu=initially_on_cpu,
            stage_offload_names=stage_offload_names,
            resident_block_indices=resident_blocks,
            adapters_on_device=adapters_on_device,
        )
        self._log_param_summary(f"preview (ep={shard.ep_size})", self)

    def _weight_sizes(self, param_dtype: torch.dtype) -> tuple[int, dict[int, int]]:
        def _mod_bytes(prefix: str, mod: nn.Module) -> int:
            total = 0
            for name, t in chain(mod.named_parameters(), mod.named_buffers()):
                elem_size = 4 if is_preview_fp32_key(f"{prefix}.{name}") else param_dtype.itemsize
                total += t.numel() * elem_size
            return total

        adapter_bytes = _mod_bytes("pre_adapter", self.pre_adapter) + _mod_bytes("post_adapter", self.post_adapter)
        block_bytes = {i: _mod_bytes(f"blocks.{i}", block) for i, block in enumerate(self.blocks)}
        return adapter_bytes, block_bytes

    def _select_stage_offload_names(self, config: dict) -> list[str]:
        budget_bytes = int(float(config.get("magi2_resident_budget_gb", 24.0)) * (1024**3))
        named = dict(self.named_parameters())
        total_bytes = sum(t.numel() * t.element_size() for t in named.values())
        if total_bytes <= budget_bytes:
            return []
        selected: list[str] = []
        remaining = total_bytes
        for layer_idx in reversed(range(self.arch_config.num_layers)):
            for suffix in ("mlp.moe_mlp.experts.w13_weight", "mlp.moe_mlp.experts.w2"):
                key = f"blocks.{layer_idx}.{suffix}"
                if key in named and remaining > budget_bytes:
                    selected.append(key)
                    remaining -= named[key].numel() * named[key].element_size()
        return selected

    def infer_block(
        self,
        block: nn.Module,
        streams: torch.Tensor,
        rope: torch.Tensor,
        modality_ids: torch.Tensor,
        used_tokens: int,
    ) -> torch.Tensor:
        return block(
            streams,
            rope=rope,
            modality_ids=modality_ids,
            used_tokens=used_tokens,
        )

    @torch.no_grad()
    def forward(
        self,
        *,
        video_latents: torch.Tensor,
        audio_latents: torch.Tensor | None,
        text_embeds: torch.Tensor,
        layout: Magi2SegmentLayout,
        coords: torch.Tensor,
        timestep: torch.Tensor,
        ref_patches: torch.Tensor | None = None,
        ref_special: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        def run_once() -> tuple[torch.Tensor, torch.Tensor | None]:
            plan, row_range = local_row_range(layout.total_tokens, self.sp_group)
            rows, rope = self.pre_adapter(
                video=video_latents,
                audio=audio_latents,
                text=text_embeds,
                layout=layout,
                coords=coords,
                timestep=timestep,
                ref_patches=ref_patches,
                ref_special=ref_special,
                row_range=row_range,
            )
            modality_ids = layout.modality_ids[row_range[0] : row_range[1]] if row_range is not None else layout.modality_ids
            rows = rows.to(self.param_dtype)
            rows, rope, modality_ids = pad_local_rows(plan, rows, rope, modality_ids)

            streams = rows.reshape(rows.shape[0], self.arch_config.num_stream, self.arch_config.hidden_size)
            streams = self._run_blocks(streams, (rope, modality_ids, plan.orig_len))
            flat = streams.reshape(streams.shape[0], self.arch_config.residual_stream_dim)
            local_proj = self.post_adapter.project(flat, layout=layout, start=plan.sp_rank * plan.local_len)
            projected = gather_packed_rows(local_proj, plan, self.sp_group)
            return self.post_adapter(projected, layout=layout)

        return self._run_with_residency(run_once)
