# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.

"""Running the released bf16 MAGI-2(-Dev) checkpoint on the S5000 stack.

The released checkpoint (one flat safetensors dir, ``model.safetensors.index.json``) differs from the W8A8
deployment checkpoints in four ways, all handled here at build/load time so the optimized runtime (SimpleFSDP
coalesced gathers, prefetch, layer cache, mHC in-place, segmented x264) is untouched:

* **Routed experts are bf16 and 2x the W8A8 bytes**: a rank's expert shard (~116 GiB) no longer fits an 80 GiB
  S5000, so the expert tensors leave the module tree entirely. :func:`load_dev_experts` reads each rank's head
  rows straight off the checkpoint into pinned host memory and :class:`ExpertStreamer` double-buffers them
  layer by layer onto the device under the compute (the first ``MAGI2_EXPERT_GPU_LAYERS`` MoE layers stay
  device-resident). The router (``router.weight``, ``router.expert_bias``) is small and lives on the device.
* **No W8A8 kernels**: :class:`Bf16CoreMultiHeadMoE` runs the routed experts as sorted grouped bf16 GEMMs with
  the release's clamped SwiGLU (:func:`dev_swiglu7_pair`, gate rows first - not the interleaved layout the
  fused FP8 kernels use). Dense MLPs / shared experts swap their activation to the chunked-halves variant.
* **Fused mHC**: the release stores one fp32 linear (``mhc_attn.proj.weight``, ``mhc_attn.bias``) per branch
  instead of the split phi/alpha/bias/norm parameterization. :class:`DevMHCHandler` computes the release
  formula (unweighted RMS norm, softmax + 20 Sinkhorn iterations) on parameters registered under the
  checkpoint's own names; ``hyper_connect_`` (the in-place optimized apply) is reused as is.
* **Plain norm weights**: the release stores norm scales directly (init ones) where the deployment checkpoints
  store them zero-centered; every ``MultiModalityRMSNorm`` gets ``weight_bias = 0.0``. The post adapter's
  final norms are unweighted in the release (no tensors in the checkpoint): they become non-persistent
  all-ones buffers.

Remaining name differences of dense tensors (``gate_up_proj`` -> ``up_gate_proj``, shared expert pairs) are
pure renames, applied by :class:`DevRenameReader` on the DCP metadata; the rows themselves are read unchanged
because the chunked activation interprets the release's [gate | up] packing directly.
"""

from __future__ import annotations

import json
import math
import os
import re
import struct
import threading
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from lightx2v.models.networks.magi2_s5000.common import print_rank_0
from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.common.pinned_host import pinned_empty
from lightx2v.models.networks.magi2_s5000.distributed import psm

# ---------------------------------------------------------------------------
# Release activation and mHC formulas
# ---------------------------------------------------------------------------


def dev_swiglu7_pair(gate: torch.Tensor, linear: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """The release's clamped SwiGLU, in fp32: ``gate.clamp(max=7) * sigmoid(1.702 gate) * (linear.clamp(+-7) + 1)``."""
    out_dtype = out_dtype or gate.dtype
    gate = gate.float().clamp(max=7.0)
    linear = linear.float().clamp(-7.0, 7.0)
    return (gate * torch.sigmoid(1.702 * gate) * (linear + 1)).to(out_dtype)


def dev_swiglu7(x: torch.Tensor, out_dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    """:func:`dev_swiglu7_pair` of [gate | linear] contiguous halves (the release packing, not interleaved)."""
    gate, linear = x.chunk(2, dim=-1)
    return dev_swiglu7_pair(gate, linear, out_dtype or x.dtype)


class DevMHC(nn.Module):
    """One branch's fused mHC parameters under the checkpoint's names: ``proj.weight`` [m * (2n + n^2), n*c]
    (per-modality groups) and ``bias`` [2n + n^2]."""

    def __init__(self, n: int, c: int, num_modality: int) -> None:
        super().__init__()
        out = 2 * n + n * n
        self.proj = nn.Module()
        self.proj.weight = nn.Parameter(torch.empty(num_modality * out, n * c, dtype=torch.float32))
        self.bias = nn.Parameter(torch.empty(out, dtype=torch.float32))
        self.num_modality = num_modality
        self.out = out


class DevMHCHandler:
    """Drop-in for ``MHCHandler`` computing the release's fused-projection formula.

    pre: ``h = rms_norm(s.flatten(1)) @ W_m.T + bias`` split into pre [n], post [n], res [n*n]; res through
    softmax + 20 row/col Sinkhorn iterations; returns (2 sigmoid(post), M, sigmoid(pre)-mixed input).
    The optimized in-place ``hyper_connect_`` apply is shared with the deployment path.
    """

    SINKHORN_ITERS = 20
    EPS = 1e-12

    def __init__(self, n_stream: int, hidden_size: int, base_handler) -> None:
        self.n = n_stream
        self.hidden_size = hidden_size
        self._base = base_handler  # apply_hpost_and_hres and shape checks

    def pre(self, s: torch.Tensor, layer: nn.Module, branch: str, modality_dispatcher):
        n = self.n
        mhc: DevMHC = layer.mhc_attn if branch == "attn" else layer.mhc_mlp
        T = s.shape[0]
        x = s.reshape(T, -1).float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
        w = mhc.proj.weight
        if mhc.num_modality == 1:
            h = x @ w.t() + mhc.bias
        else:
            sizes = modality_dispatcher.group_size_cpu
            w = w.view(mhc.num_modality, mhc.out, -1)
            h = torch.empty(T, mhc.out, dtype=torch.float32, device=s.device)
            start = 0
            for m, rows in enumerate(sizes):
                if rows:
                    h[start : start + rows] = x[start : start + rows] @ w[m].t()
                start += rows
            h += mhc.bias
        pre, post, res = h.split([n, n, n * n], dim=-1)
        m = torch.softmax(res.view(T, n, n), dim=-1) + self.EPS
        for _ in range(self.SINKHORN_ITERS):
            m = m / (m.sum(dim=-2, keepdim=True) + self.EPS)
            m = m / (m.sum(dim=-1, keepdim=True) + self.EPS)
        mixed = torch.einsum("tn,tnc->tc", torch.sigmoid(pre), s.float())
        return (2 * torch.sigmoid(post)).to(s.dtype), m.to(s.dtype), mixed.to(s.dtype)

    def apply_hpost_and_hres(self, res, out, h_post, h_res):
        return self._base.apply_hpost_and_hres(res=res, out=out, h_post=h_post, h_res=h_res)


# ---------------------------------------------------------------------------
# Dense attention (the release has no tile indexer / window_dsa plan)
# ---------------------------------------------------------------------------


def magi2_dense_attn_cp(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, sink: torch.Tensor) -> torch.Tensor:
    """Full bidirectional attention with sinks on this rank's [1, seq, heads, dim] q / k / v, the Ulysses
    all-to-alls inside the op (the dense twin of ``magi2_window_dsa_attn_cp``; the release attends every valid
    token to every other and a sink only rescales the row by its softmax mass)."""
    from lightx2v.models.networks.magi2_s5000.model.magi2 import modeling as M
    from lightx2v.models.networks.magi2_s5000.distributed.all_to_all import (
        batch_scatter_head_gather_seqlen,
        scatter_seqlen_gather_head,
        rank_major_to_heads,
    )
    from lightx2v.models.networks.magi2_s5000.ops.attention import flex_attn_with_sink

    query, key, value = (t.squeeze(0).bfloat16() for t in (query, key, value))
    sink_or_none = M.attention_sinks_for_cp(None if sink is None or sink.numel() == 0 else sink)
    group, row_group = M._attention_groups(query.shape[1]) if psm.get_world_size("cp") > 1 else (None, None)
    if row_group is not None:
        raise RuntimeError("dev-bf16 dense attention supports in-node Ulysses only (no query-row split)")
    cp_size = 1 if group is None else torch.distributed.get_world_size(group)
    split_sizes = [query.shape[0]] * cp_size
    if cp_size > 1:
        gathered = []
        for t in (query, key, value):
            gathered += batch_scatter_head_gather_seqlen([t], split_sizes, group)
            storage = t.untyped_storage()
            if storage.nbytes() == t.numel() * t.element_size():
                storage.resize_(0)
        query, key, value = (t.contiguous() for t in gathered)
    S = query.shape[0]
    ranges = torch.tensor([[0, S]], dtype=torch.int32, device=query.device)
    # attn type 0: full bidirectional.
    type_map = torch.zeros(1, dtype=torch.int32, device=query.device)
    out, _ = flex_attn_with_sink(query, key, value, ranges, ranges, type_map, S, sink_or_none)
    out = out.to(query.dtype)
    if cp_size > 1:
        out = rank_major_to_heads(scatter_seqlen_gather_head(out, split_sizes, group), cp_size)
    return out


# ---------------------------------------------------------------------------
# bf16 routed experts
# ---------------------------------------------------------------------------


class ExpertStreamer:
    """Host-pinned expert weights, double-buffered onto the device one MoE layer ahead of the compute.

    ``register(moe, tensors)``: a layer's {name: tensor}; host-pinned tensors stream, device tensors are
    resident. Streamed layers rotate through two device buffer sets; the copy of layer ``i+2`` is issued on a
    side stream right after layer ``i`` releases its buffer set, gated on an event of the compute stream, so a
    buffer is never overwritten while its layer still runs. The weights never change, so the ring needs no
    per-request reset.
    """

    def __init__(self) -> None:
        self.device = PLATFORM.device()
        self.copy_stream = PLATFORM.Stream()
        self.entries: list[tuple[nn.Module, dict[str, torch.Tensor]]] = []
        self.order: dict[int, int] = {}  # id(module) -> position among streamed
        self.buffers: list[dict[str, torch.Tensor]] = []
        self.ready: list[Optional[torch.Event]] = []
        self._started = False

    def register(self, moe: nn.Module, tensors: dict[str, torch.Tensor]) -> None:
        if all(t.device.type != "cpu" for t in tensors.values()):
            moe._dev_weights = tensors  # resident
            return
        self.order[id(moe)] = len(self.entries)
        self.entries.append((moe, tensors))
        moe._dev_weights = None
        moe.register_forward_pre_hook(self._pre_hook)
        moe.register_forward_hook(self._post_hook)

    def _ensure_buffers(self) -> None:
        if self.buffers:
            return
        _, tensors = self.entries[0]
        for _ in range(2):
            self.buffers.append(
                {name: torch.empty_like(t, device=self.device) for name, t in tensors.items() if t.device.type == "cpu"}
            )
        self.ready = [None] * len(self.entries)

    def _issue_copy(self, pos: int, wait_event: Optional[torch.Event]) -> None:
        moe, tensors = self.entries[pos]
        buf = self.buffers[pos % 2]
        with PLATFORM.stream(self.copy_stream):
            if wait_event is not None:
                self.copy_stream.wait_event(wait_event)
            for name, t in tensors.items():
                if t.device.type == "cpu":
                    buf[name].copy_(t, non_blocking=True)
            ev = PLATFORM.Event()
            ev.record(self.copy_stream)
        self.ready[pos] = ev

    def _start(self) -> None:
        self._ensure_buffers()
        self._issue_copy(0, None)
        if len(self.entries) > 1:
            self._issue_copy(1, None)
        self._started = True

    def _pre_hook(self, moe: nn.Module, args):
        if not self._started:
            self._start()
        pos = self.order[id(moe)]
        ev = self.ready[pos]
        if ev is None:  # out-of-order call: copy synchronously
            self._issue_copy(pos, None)
            ev = self.ready[pos]
        PLATFORM.current_stream().wait_event(ev)
        tensors = self.entries[pos][1]
        buf = self.buffers[pos % 2]
        moe._dev_weights = {name: (buf[name] if t.device.type == "cpu" else t) for name, t in tensors.items()}
        return None

    def _post_hook(self, moe: nn.Module, args, output):
        pos = self.order[id(moe)]
        self.ready[pos] = None
        moe._dev_weights = None
        done = PLATFORM.Event()
        done.record(PLATFORM.current_stream())
        nxt = (pos + 2) % len(self.entries)
        if nxt != pos and self.ready[nxt] is None:
            self._issue_copy(nxt, done)
        return None


def _bf16_moe_expert_forward(moe, x_heads: torch.Tensor, topk_probs: torch.Tensor, topk_indices: torch.Tensor) -> torch.Tensor:
    """Weighted sum of the routed experts: rows sorted by (local head, expert), one bf16 GEMM pair per expert.

    ``x_heads`` [T, lH, d], ``topk_probs`` / ``topk_indices`` [lH, T, K] (head-major as ``_route`` returns).
    """
    w = moe._dev_weights
    W_gate_up, W_down = w["W_gate_up"], w["W_down"]
    T, lH, d = x_heads.shape
    K, E, f = moe.topk, moe.num_experts, moe.d_expert
    device = x_heads.device

    # Flatten (head, token, k) -> global row ids sorted by flat expert id (head * E + expert).
    flat_experts = (topk_indices + torch.arange(lH, device=device).view(lH, 1, 1) * E).reshape(-1)
    order = torch.argsort(flat_experts, stable=True)
    counts = torch.bincount(flat_experts, minlength=lH * E)
    heads_idx = order // (T * K)
    tokens_idx = (order % (T * K)) // K
    weights = topk_probs.reshape(-1)[order].float()

    inputs = x_heads[tokens_idx, heads_idx]
    outputs = torch.empty_like(inputs)
    bounds = torch.zeros(lH * E + 1, dtype=torch.int64)
    torch.cumsum(counts.cpu(), dim=0, out=bounds[1:])
    bounds_list = bounds.tolist()
    for e in range(lH * E):
        lo, hi = bounds_list[e], bounds_list[e + 1]
        if hi == lo:
            continue
        rows = inputs[lo:hi]
        gu = rows @ W_gate_up[e].t()  # [n, 2f]
        hidden = dev_swiglu7_pair(gu[:, :f], gu[:, f:], torch.bfloat16)
        outputs[lo:hi] = hidden @ W_down[e].t()

    out = torch.zeros(T * lH, d, dtype=torch.float32, device=device)
    out.index_add_(0, tokens_idx * lH + heads_idx, outputs.float() * weights[:, None])
    return out.view(T, lH, d).to(x_heads.dtype)


def promote_moe_to_bf16(moe) -> None:
    """Strip a meta-built ``CoreMultiHeadMoE`` to the release-bf16 runtime shape.

    The big expert tensors (``W_upgate``/``W_down``) and the router (``gate``) leave the parameter registry:
    :func:`load_dev_experts` reads them off the checkpoint itself, outside DCP and SimpleFSDP. ``expert_bias``
    stays a buffer only in name: it is re-registered non-persistent so the DCP loader does not look for it.
    """
    from lightx2v.models.networks.magi2_s5000.model.magi2.modeling import CoreMultiHeadMoE

    if not isinstance(moe, CoreMultiHeadMoE):
        raise TypeError(f"expected CoreMultiHeadMoE, got {type(moe).__name__}")
    if moe.balance is not None or moe.ep_pad_heads:
        raise RuntimeError("the bf16 dev runtime expects an even head split (16 heads over <=16 EP ranks)")
    for name in ("W_upgate", "W_down") if hasattr(moe, "W_upgate") else ("W_gate", "W_up", "W_down"):
        delattr(moe, name)
    del moe.gate
    for bname in ("expert_bias", "expert_bias_ema"):
        t = moe.router._buffers.pop(bname)
        moe.router.register_buffer(bname, torch.zeros_like(t, device="cpu"), persistent=False)
    moe._dev_weights = None

    def _moe_op(x: torch.Tensor, slots=None, _moe=moe):
        if slots is not None:
            raise RuntimeError("bf16 dev MoE does not run the balanced layout")
        w = _moe._dev_weights
        if w is None:
            raise RuntimeError("expert weights not staged (ExpertStreamer hook did not run)")
        return _moe._routed_forward(
            x, w["gate"], lambda t, p, i: _bf16_moe_expert_forward(_moe, t, p, i), expert_bias=w["expert_bias"]
        )

    moe._moe_op = _moe_op


# ---------------------------------------------------------------------------
# Model surgery
# ---------------------------------------------------------------------------

DEV_ENV = "MAGI2_DEV_BF16"


def dev_bf16_enabled() -> bool:
    return os.environ.get(DEV_ENV, "0") == "1"


def convert_to_dev_bf16(model: nn.Module, model_config) -> nn.Module:
    """In-place promotion of a meta-built base ``Transformer`` to the release-bf16 runtime (see module doc)."""
    from lightx2v.models.networks.magi2_s5000.model.magi2.modeling import MLP, MultiHeadMoELayer
    from lightx2v.models.networks.magi2_s5000.model.magi2._common import MultiModalityRMSNorm

    n = model_config.mhc_config.num_stream
    c = model_config.hidden_size
    # (module, attribute, checkpoint fqn, model shape): small tensors whose stored shape differs from the
    # module's (e.g. sinks [heads] vs [sink_tokens, heads]); read by load_dev_experts, kept on the device.
    manual: list[tuple[nn.Module, str, str, tuple]] = []
    model._dev_manual_loads = manual
    for i, layer in enumerate(model.block.layers):
        attn = layer.attention
        if "sinks" in attn._parameters:
            shape = tuple(attn._parameters["sinks"].shape)
            del attn._parameters["sinks"]
            attn.sinks = None
            manual.append((attn, "sinks", f"block.layers.{i}.attention.sinks", shape))
        num_modality = getattr(layer.mhc_norm, "num_modality", 1)
        # Fused mHC under the checkpoint's names; the split parameterization leaves the registry.
        for name in list(layer._parameters):
            if name.startswith("mhc_"):
                del layer._parameters[name]
        del layer.mhc_norm
        layer.mhc_attn = DevMHC(n, c, num_modality)
        layer.mhc_mlp = DevMHC(n, c, num_modality)
        layer.mhc_handler = DevMHCHandler(n, c, layer.mhc_handler)

        if isinstance(layer.mlp, MultiHeadMoELayer):
            promote_moe_to_bf16(layer.mlp.moe_mlp)
            layer.mlp.activation_func = dev_swiglu7
            layer.mlp._shared_experts_packed = False
            layer.mlp._shared_expert_forward = _dev_shared_expert_forward.__get__(layer.mlp)
        elif isinstance(layer.mlp, MLP):
            layer.mlp.activation_func = dev_swiglu7
            layer.mlp._up_gate_packed = False

    # The release stores plain norm scales (init ones), not the zero-centered ones of the W8A8 checkpoints.
    for module in model.modules():
        if isinstance(module, MultiModalityRMSNorm):
            module.weight_bias = 0.0
    # Unweighted final norms: all-ones non-persistent buffers (with weight_bias 0 the scale is exactly 1).
    for mod_name in ("final_norm_video", "final_norm_audio"):
        norm = getattr(model.post_adapter, mod_name, None)
        if norm is not None and "weight" in norm._parameters:
            shape = norm._parameters["weight"].shape
            del norm._parameters["weight"]
            norm.register_buffer("weight", torch.ones(shape, dtype=torch.float32, device="cpu"), persistent=False)
    print_rank_0("[dev-bf16] promoted model: fused mHC, chunked SwiGLU7, bf16 MoE, weight_bias=0")
    return model


def _dev_shared_expert_forward(self, norm_output: torch.Tensor, modality_dispatcher) -> torch.Tensor:
    """Shared + modality-specific expert pair with the chunked activation applied per projection."""
    x1 = dev_swiglu7(self.shared_expert_fc1(norm_output), torch.bfloat16)
    x2 = dev_swiglu7(
        self.modality_specific_shared_expert_fc1(norm_output, modality_dispatcher=modality_dispatcher), torch.bfloat16
    )
    return self.shared_expert_fc2(x1) + self.modality_specific_shared_expert_fc2(
        x2.contiguous(), modality_dispatcher=modality_dispatcher
    )


# ---------------------------------------------------------------------------
# Checkpoint reading
# ---------------------------------------------------------------------------

# Dense tensors of the release that live under another name in this stack. Rows are read unchanged.
_RENAMES = (
    (re.compile(r"\.mlp\.gate_up_proj\."), ".mlp.up_gate_proj."),
    (re.compile(r"\.mlp\.shared_gate_up_proj\."), ".mlp.shared_expert_fc1."),
    (re.compile(r"\.mlp\.shared_down_proj\."), ".mlp.shared_expert_fc2."),
    (re.compile(r"\.mlp\.modality_gate_up_proj\."), ".mlp.modality_specific_shared_expert_fc1."),
    (re.compile(r"\.mlp\.modality_down_proj\."), ".mlp.modality_specific_shared_expert_fc2."),
)


def _rename(fqn: str) -> str:
    for pat, repl in _RENAMES:
        fqn = pat.sub(repl, fqn)
    return fqn


def make_dev_reader_cls():
    from lightx2v.models.networks.magi2_s5000.distributed.simple_fsdp.dcp_loader import SafetensorsDirReader

    from functools import partial

    from torch.futures import Future

    from lightx2v.models.networks.magi2_s5000.model.magi2 import fast_safetensors

    class DevRenameReader(SafetensorsDirReader):
        """The flat release checkpoint with this stack's dense names on the DCP metadata."""

        _orig_fqn: dict[str, str]

        def read_metadata(self):
            meta = super().read_metadata()
            if getattr(meta, "_dev_renamed", False):
                return meta
            self._orig_fqn = {}
            renamed_meta = {}
            for k, v in meta.state_dict_metadata.items():
                rk = _rename(k)
                self._orig_fqn[rk] = k
                renamed_meta[rk] = v
            meta.state_dict_metadata = renamed_meta
            renamed_storage = {}
            for idx, info in meta.storage_data.items():
                renamed_storage[type(idx)(fqn=_rename(idx.fqn), offset=idx.offset, index=idx.index)] = info
            meta.storage_data = renamed_storage
            meta._dev_renamed = True
            return meta

        def read_data(self, plan, planner):
            # The parent's fast path, but the file headers know the checkpoint's own names.
            paths = {self.storage_data[item.storage_index].relative_path for item in plan.items}
            headers = {path: fast_safetensors.read_header(path) for path in paths}
            reads, rest = [], []
            for item in plan.items:
                path = self.storage_data[item.storage_index].relative_path
                fqn = item.storage_index.fqn
                entry = headers[path][self._orig_fqn.get(fqn, fqn)]
                span = fast_safetensors.slice_range(entry, item.storage_offsets, item.lengths)
                if span is None:
                    rest.append(item)
                    continue
                target = planner.resolve_tensor(item).detach()
                commit = partial(planner.commit_tensor, item)
                reads.append(fast_safetensors.Read(path, *span, entry.dtype, target, commit))
            import time as _t

            t0 = _t.perf_counter()
            nbytes = fast_safetensors.read_all(reads)
            print_rank_0(
                f"[dev-bf16] dense read {nbytes / 2**30:.1f} GiB in {_t.perf_counter() - t0:.1f}s; "
                f"{len(rest)} request(s) via the stock reader"
            )
            if rest:
                from dataclasses import replace

                return super(SafetensorsDirReader, self).read_data(replace(plan, items=rest), planner)
            fut: Future[None] = Future()
            fut.set_result(None)
            return fut

    return DevRenameReader


def _read_header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n)), 8 + n


_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}


_READ_CHUNK = 256 * 2**20


def _read_rows(path: str, entry: dict, data_offset: int, row_lo: int, row_hi: int, target: torch.Tensor) -> None:
    """Rows [row_lo, row_hi) of a dim0-contiguous safetensors tensor straight into ``target``'s storage.

    Reads in 256 MiB chunks and drops each chunk from the page cache right away (POSIX_FADV_DONTNEED): these
    reads pass ~900 GB through the node once, and letting them sit in the cache while hundreds of GiB are
    being page-locked starves the kernel (and the kubelet) into compaction stalls.
    """
    shape, dtype = entry["shape"], _DTYPES[entry["dtype"]]
    row_numel = int(math.prod(shape[1:])) if len(shape) > 1 else 1
    itemsize = torch.empty((), dtype=dtype).element_size()
    start = data_offset + entry["data_offsets"][0] + row_lo * row_numel * itemsize
    nbytes = (row_hi - row_lo) * row_numel * itemsize
    assert target.numel() * target.element_size() == nbytes, (target.shape, row_hi - row_lo, shape)
    flat = target.view(torch.uint8).view(-1)
    view = memoryview(flat.numpy())
    fd = os.open(path, os.O_RDONLY)
    try:
        done = 0
        while done < nbytes:
            want = min(_READ_CHUNK, nbytes - done)
            got = os.preadv(fd, [view[done : done + want]], start + done)
            if got <= 0:
                raise IOError(f"short read on {path} at {start + done}")
            done += got
            try:
                os.posix_fadvise(fd, start, done, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
    finally:
        os.close(fd)


def load_dev_experts(model: nn.Module, ckpt_dir: str, streamer: ExpertStreamer, gpu_layers: int, threads: Optional[int] = None) -> None:
    """Each rank's expert head rows and routers from the flat checkpoint into pinned host (or device) tensors.

    The expert tensors hold every head, head-major ([num_heads * num_experts, ...]); EP rank r owns rows
    [r * lH * E, (r+1) * lH * E). The first ``gpu_layers`` MoE layers land directly on the device and stay
    there; the rest are pinned host memory for the streamer.
    """
    from lightx2v.models.networks.magi2_s5000.model.magi2.modeling import MultiHeadMoELayer

    index = json.load(open(os.path.join(ckpt_dir, "model.safetensors.index.json")))["weight_map"]
    headers: dict[str, tuple[dict, int]] = {}

    def entry(fqn: str) -> tuple[str, dict, int]:
        path = os.path.join(ckpt_dir, index[fqn])
        if path not in headers:
            headers[path] = _read_header(path)
        header, data_offset = headers[path]
        return path, header[fqn], data_offset

    device = PLATFORM.device()
    for mod, attr, fqn, shape in getattr(model, "_dev_manual_loads", []):
        path, e, data_offset = entry(fqn)
        t = torch.empty(e["shape"], dtype=_DTYPES[e["dtype"]], device="cpu")
        _read_rows(path, e, data_offset, 0, e["shape"][0] if e["shape"] else 1, t)
        setattr(mod, attr, t.view(shape).to(device))
    jobs: list[tuple] = []
    moe_layers = [
        (i, layer.mlp.moe_mlp) for i, layer in enumerate(model.block.layers) if isinstance(layer.mlp, MultiHeadMoELayer)
    ]
    for pos, (i, moe) in enumerate(moe_layers):
        lE = moe.local_flatten_num_experts
        ep_rank = psm.get_local_rank("ep") if moe.ep_size > 1 else 0
        row_lo = ep_rank * lE
        resident = pos < gpu_layers
        prefix = f"block.layers.{i}.mlp.moe_mlp."
        tensors: dict[str, torch.Tensor] = {}
        for name, fqn, rows in (
            ("W_gate_up", prefix + "W_gate_up", (row_lo, row_lo + lE)),
            ("W_down", prefix + "W_down", (row_lo, row_lo + lE)),
            ("gate", prefix + "router.weight", (row_lo, row_lo + lE)),
            ("expert_bias", prefix + "router.expert_bias", (row_lo, row_lo + lE)),
        ):
            path, e, data_offset = entry(fqn)
            shape = [rows[1] - rows[0]] + list(e["shape"][1:])
            pin = name in ("W_gate_up", "W_down") and not resident
            # Allocation (and its page-locking) happens in the read worker, so the kernel locks pages at the
            # pace of the reads instead of in one burst.
            jobs.append((path, e, data_offset, rows, tensors, name, shape, pin))
        moe._dev_tensors_meta = (tensors, resident)

    threads = threads or int(os.environ.get("MAGI2_EXPERT_LOAD_THREADS", "2"))
    # The ranks' read+pin phases are staggered so the page-lock bursts do not land on the kernel at once.
    rank = psm.get_local_rank("ep") if psm.get_world_size("ep") > 1 else 0
    import time as _t0

    _t0.sleep(rank * 3.0)
    lock = threading.Lock()
    todo = list(jobs)

    def worker():
        while True:
            with lock:
                if not todo:
                    return
                path, e, data_offset, rows, tensors, name, shape, pin = todo.pop()
            if pin:
                # In-place page-locked mmap (pinned_empty): torch's pinned cache would round to powers of two.
                t = pinned_empty(int(math.prod(shape)), _DTYPES[e["dtype"]]).view(shape)
            else:
                t = torch.empty(shape, dtype=_DTYPES[e["dtype"]], device="cpu")
            _read_rows(path, e, data_offset, rows[0], rows[1], t)
            with lock:
                tensors[name] = t

    threads_ = [threading.Thread(target=worker) for _ in range(threads)]
    import time as _time

    t0 = _time.perf_counter()
    for th in threads_:
        th.start()
    for th in threads_:
        th.join()
    nbytes = sum(int(math.prod(j[6])) * _DTYPES[j[1]["dtype"]].itemsize for j in jobs)
    print_rank_0(
        f"[dev-bf16] expert read: {nbytes / 2**30:.1f} GiB/rank in {_time.perf_counter() - t0:.1f}s "
        f"({nbytes / 2**30 / max(_time.perf_counter() - t0, 1e-9):.2f} GiB/s), gpu-resident layers: {gpu_layers}"
    )

    for pos, (i, moe) in enumerate(moe_layers):
        tensors, resident = moe._dev_tensors_meta
        del moe._dev_tensors_meta
        # Router always on device; big tensors per residency.
        staged = {}
        for name, t in tensors.items():
            if name in ("gate", "expert_bias") or resident:
                staged[name] = t.to(device)
            else:
                staged[name] = t
        # expert_bias also fills the (non-persistent) module buffer some codepaths read.
        moe.router.expert_bias = staged["expert_bias"]
        moe.router.expert_bias_ema = staged["expert_bias"]
        streamer.register(moe, staged)
        if resident:
            moe._dev_weights = staged
