# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");

import math
from typing import Literal

import torch

from lightx2v.models.networks.magi2_s5000.ops.common import mhc as mhc_ops


class MHCHandler:
    """High-performance mHC helper with local Triton inference kernels."""

    def __init__(
        self,
        n_stream: int,
        hidden_size: int,
        num_sk_iters: int = 20,
        sk_eps: float = 1e-12,
        use_matmul_scale: bool = True,
        sinkhorn_pattern: str = "row",
        use_legacy_sinkhorn_softmax: bool = True,
    ) -> None:
        if sinkhorn_pattern not in ("row", "col"):
            raise ValueError(f"sinkhorn_pattern must be 'row' or 'col', got {sinkhorn_pattern!r}")
        self.n = n_stream
        self.hidden_size = hidden_size
        self.num_sk_iters = num_sk_iters
        self.sk_eps = sk_eps
        self.sinkhorn_row_pattern = sinkhorn_pattern == "row"
        self.use_legacy_sinkhorn_softmax = use_legacy_sinkhorn_softmax
        self.matmul_scale = 1.0 / math.sqrt(float(n_stream * hidden_size)) if use_matmul_scale else 1.0

    def pre(
        self, s: torch.Tensor, layer: torch.nn.Module, branch: Literal["attn", "mlp"], modality_dispatcher
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The activated (h_post, h_res) of ``layer``'s ``branch`` and its Hpre-mixed input, in ``s.dtype``, from the
        layer's ``mhc_norm`` and ``mhc_*_{branch}`` parameters."""
        self._check_mstream_shape(s)
        norm = layer.mhc_norm
        group_sizes = [len(s)] if norm.num_modality == 1 else modality_dispatcher.group_size_cpu
        split_rows = modality_dispatcher.split_rows
        if split_rows is not None and norm.num_modality == 1:
            split_rows = [sum(split_rows)]
        # pre, post, res: the order of phi's columns.
        if branch == "attn":
            alphas = (layer.mhc_alpha_pre_attn, layer.mhc_alpha_post_attn, layer.mhc_alpha_res_attn)
            biases = (layer.mhc_bias_pre_attn, layer.mhc_bias_post_attn, layer.mhc_bias_res_attn)
            phi = layer.mhc_phi_fused_attn
        else:
            alphas = (layer.mhc_alpha_pre_mlp, layer.mhc_alpha_post_mlp, layer.mhc_alpha_res_mlp)
            biases = (layer.mhc_bias_pre_mlp, layer.mhc_bias_post_mlp, layer.mhc_bias_res_mlp)
            phi = layer.mhc_phi_fused_mlp
        alpha = torch.cat([a.flatten() for a in alphas])
        bias = torch.cat([b.flatten() for b in biases])
        args = (
            self.matmul_scale,
            self.num_sk_iters,
            norm.eps,
            self.sk_eps,
            self.sinkhorn_row_pattern,
            self.use_legacy_sinkhorn_softmax,
        )
        return mhc_ops.mhc_pre(s, norm.weight, group_sizes, phi, alpha, bias, *args, split_rows=split_rows)

    def apply_hpost_and_hres(
        self, res: torch.Tensor, out: torch.Tensor, h_post: torch.Tensor, h_res: torch.Tensor
    ) -> torch.Tensor:
        """The next residual. Run eagerly, it is written over ``res``, which the caller must not read again."""
        self._check_mstream_shape(res)
        self._check_sstream_shape(out)
        if torch.compiler.is_compiling():
            return mhc_ops.hyper_connect(res, out, h_post, h_res)
        return mhc_ops.hyper_connect_(res, out, h_post, h_res)

    def _check_sstream_shape(self, x: torch.Tensor) -> None:
        if x.dim() != 2 or x.size(-1) != self.hidden_size:
            raise ValueError(f"Expected single-stream shape (T, {self.hidden_size}), got {tuple(x.shape)}")

    def _check_mstream_shape(self, x: torch.Tensor) -> None:
        if x.dim() != 3 or x.size(1) != self.n or x.size(-1) != self.hidden_size:
            raise ValueError(f"Expected multi-stream shape (T, {self.n}, {self.hidden_size}), got {tuple(x.shape)}")
