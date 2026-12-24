# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

from __future__ import annotations

import torch

from lightx2v.models.networks.magi2_s5000.model.magi2.quant.grouped_fp8_linear import Fp8GroupedLinear


def _dense_linear_names(layer: torch.nn.Module) -> list[str]:
    from lightx2v.models.networks.magi2_s5000.model.magi2.modeling import MLP, MultiHeadMoELayer

    names = ["attention.linear_qkv", "attention.linear_proj"]
    if isinstance(layer.mlp, MLP):
        names += ["mlp.up_gate_proj", "mlp.down_proj"]
    elif isinstance(layer.mlp, MultiHeadMoELayer):
        names += [
            f"mlp.{name}"
            for name in (
                "split_linear",
                "merge_linear",
                "shared_expert_fc1",
                "shared_expert_fc2",
                "modality_specific_shared_expert_fc1",
                "modality_specific_shared_expert_fc2",
            )
        ]
    else:
        raise TypeError(f"Unsupported Magi2 MLP module: {type(layer.mlp).__name__}")
    return names


def convert_to_w8a8(model: torch.nn.Module) -> torch.nn.Module:
    """Install the SmoothQuant W8A8 modules a quantized magi2 checkpoint loads into: every dense grouped linear of
    the transformer layers becomes an :class:`Fp8GroupedLinear` (FP8 weights, per-token dynamic FP8 activations) and
    every routed MoE takes FP8 expert buffers in place of its BF16 weights."""
    from lightx2v.models.networks.magi2_s5000.model.magi2._common import CustomGroupedLinear
    from lightx2v.models.networks.magi2_s5000.model.magi2.modeling import MultiHeadMoELayer

    from lightx2v.models.networks.magi2_s5000.model.magi2.quant.quantized_moe import QuantCoreMultiHeadMoE

    for layer in model.block.layers:
        for name in _dense_linear_names(layer):
            parent_name, attr = name.rsplit(".", 1)
            parent = layer.get_submodule(parent_name)
            linear = getattr(parent, attr)
            if not isinstance(linear, CustomGroupedLinear):
                raise TypeError(f"Expected CustomGroupedLinear at {name}, got {type(linear).__name__}")
            quant_linear = Fp8GroupedLinear(
                in_features=linear.in_features,
                out_features=linear.out_features,
                num_experts=linear.num_experts,
                bias=linear.bias is not None,
                dtype=linear.weight.dtype,
                device=linear.weight.device,
            )
            setattr(parent, attr, quant_linear)
        if isinstance(layer.mlp, MultiHeadMoELayer):
            QuantCoreMultiHeadMoE.promote(layer.mlp.moe_mlp).replace_experts_with_fp8_buffers()
    return model
