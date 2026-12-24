# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Quantized Magi2 routed experts (SmoothQuant W8A8).

The float model in :mod:`inference.model.magi2.modeling` owns topology, routing, and
expert-parallel communication only. Conversion promotes the existing float
modules to :class:`QuantCoreMultiHeadMoE` in place: a Magi2 checkpoint is large
enough that constructing a second module tree, even briefly, is not acceptable.
In-place promotion preserves object identity, hooks, registry entries, and
state-dict paths; the conversion then replaces only the expert weights.
"""

from __future__ import annotations

from functools import partial

from typing import Optional

import torch
from torch import nn

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.ops import mh_moe_w8a8_experts, mh_moe_w8a8_max_rows, prepare_mh_moe_w8a8_
from lightx2v.models.networks.magi2_s5000.model.magi2.modeling import MOE_CHUNK_ABOVE_TOKENS, MOE_CHUNK_TOKENS, CoreMultiHeadMoE

W8A8_MOE_BUFFER_DTYPES: dict[str, torch.dtype] = {
    "Wgu_fp8": torch.float8_e4m3fn,
    "Wd_fp8": torch.float8_e4m3fn,
    "div_x": torch.float32,
    "out_g": torch.float32,
    "out_u": torch.float32,
    "mul_h": torch.float32,
    "out_d": torch.float32,
}


class QuantCoreMultiHeadMoE(CoreMultiHeadMoE):
    """Routed Magi2 MoE with FP8 expert weights and static SmoothQuant scales."""

    @classmethod
    def promote(cls, module: CoreMultiHeadMoE) -> "QuantCoreMultiHeadMoE":
        if type(module) is not CoreMultiHeadMoE:
            raise TypeError(f"Expected CoreMultiHeadMoE, got {type(module).__name__}")
        module.__class__ = cls
        return module

    @torch.no_grad()
    def replace_experts_with_fp8_buffers(self) -> None:
        device = self.W_down.device
        e, d_head, d_expert = self.local_flatten_num_experts, self.d_head, self.d_expert
        shapes = {
            "Wgu_fp8": (e, d_expert // 32, d_head, 64),
            "Wd_fp8": (e, d_expert, d_head),
            "div_x": (e, d_head),
            "out_g": (e,),
            "out_u": (e,),
            "mul_h": (e, d_expert),
            "out_d": (e,),
        }
        for name in ("W_upgate", "W_down") if hasattr(self, "W_upgate") else ("W_gate", "W_up", "W_down"):
            delattr(self, name)
        for name, shape in shapes.items():
            self.register_parameter(
                name, nn.Parameter(torch.empty(shape, dtype=W8A8_MOE_BUFFER_DTYPES[name], device=device), requires_grad=False)
            )
        self.register_load_state_dict_post_hook(self._prepare_w8a8_after_load)

    def _w8a8_checkpoint_weights(self) -> dict[str, torch.Tensor]:
        """Return persistent parameters, never computed/all-gathered weights.

        SimpleFSDP installs property getters without ``parametrizations``.
        Reading those properties yields temporary tensors, so in-place packing
        must instead use the registered DTensors (the converter edits local shards).
        """
        parametrizations = getattr(self, "parametrizations", None)
        return {
            name: (
                getattr(parametrizations, name).original
                if parametrizations is not None and hasattr(parametrizations, name)
                else self._parameters[name]
            )
            for name in ("Wgu_fp8", "Wd_fp8")
        }

    @torch.no_grad()
    def _prepare_w8a8_after_load(self, module, incompatible_keys) -> None:
        """Put the FP8 weights in the layout the expert kernel reads. SimpleFSDP's DCP loader writes canonical
        shards directly, then invokes post-hooks after rebuilding the parameters."""
        if PLATFORM.is_available():
            prepare_mh_moe_w8a8_(self._w8a8_checkpoint_weights())

    def _quantized_flash_forward(
        self, x_heads: torch.Tensor, topk_probs: torch.Tensor, topk_indices: torch.Tensor, state: tuple[torch.Tensor, ...]
    ) -> torch.Tensor:
        return mh_moe_w8a8_experts(
            x_heads, topk_probs, topk_indices, *state, num_experts=self.num_experts
        )

    def _quantized_forward_impl(
        self, x: torch.Tensor, gate: torch.Tensor, state: tuple[torch.Tensor, ...], expert_bias: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        rows = mh_moe_w8a8_max_rows()
        return self._routed_forward(
            x, gate, partial(self._quantized_flash_forward, state=state), expert_rows=rows, expert_bias=expert_bias
        )

    def _moe_op_split(self, x: torch.Tensor, boundary: int) -> torch.Tensor:
        """x [T, 1, d_head]: rows before ``boundary`` through local head slot 0's experts, the rest through slot 1's,
        each routed by its own slot and all of them in one expert pass over both slots' experts (the balanced layout's
        whole and split head). Chunked as :meth:`_routed_forward` chunks one head."""
        experts = self.num_experts
        state = (self.Wgu_fp8, self.Wd_fp8, self.div_x, self.out_g, self.out_u, self.mul_h, self.out_d)
        T = x.shape[0]

        def route(lo: int, hi: int) -> tuple[torch.Tensor, torch.Tensor]:
            parts = []
            for slot, a, b in ((0, lo, min(hi, boundary)), (1, max(lo, boundary), hi)):
                if b > a:
                    rows = slice(slot * experts, (slot + 1) * experts)
                    probs, indices = self._route(x[a:b], self.gate[rows], self.router.expert_bias[rows])
                    parts.append((probs, indices + slot * experts if slot else indices))
            if len(parts) == 1:
                return parts[0]
            # Routing is head-major: [heads, tokens, top_k], as _routed_forward concatenates its chunks.
            return torch.cat([p for p, _ in parts], dim=1), torch.cat([i for _, i in parts], dim=1)

        chunk = MOE_CHUNK_TOKENS if T > MOE_CHUNK_ABOVE_TOKENS else T
        per_call = chunk * max(1, mh_moe_w8a8_max_rows() // (chunk * self.topk)) if T > MOE_CHUNK_ABOVE_TOKENS else T
        outputs = []
        for lo in range(0, T, per_call):
            hi = min(T, lo + per_call)
            routed = [route(c, min(c + chunk, hi)) for c in range(lo, hi, chunk)]
            probs = routed[0][0] if len(routed) == 1 else torch.cat([p for p, _ in routed], dim=1)
            indices = routed[0][1] if len(routed) == 1 else torch.cat([i for _, i in routed], dim=1)
            outputs.append(mh_moe_w8a8_experts(x[lo:hi], probs, indices, *state, num_experts=2 * experts))
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs)

    def _moe_op(self, x: torch.Tensor, slots: Optional[tuple[int, int]] = None) -> torch.Tensor:
        state = (self.Wgu_fp8, self.Wd_fp8, self.div_x, self.out_g, self.out_u, self.mul_h, self.out_d)
        if slots is None:
            return self._quantized_forward_impl(x, self.gate, state)
        # Some local head slots: their experts are consecutive rows of every expert tensor.
        rows = slice(slots[0] * self.num_experts, (slots[0] + slots[1]) * self.num_experts)
        return self._quantized_forward_impl(
            x, self.gate[rows], tuple(t[rows] for t in state), self.router.expert_bias[rows]
        )


__all__ = ["QuantCoreMultiHeadMoE", "W8A8_MOE_BUFFER_DTYPES"]
