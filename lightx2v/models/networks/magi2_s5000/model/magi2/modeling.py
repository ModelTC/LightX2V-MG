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

import contextlib
import math
import os
from dataclasses import dataclass
from typing import Callable, Iterator, NamedTuple, Optional

os.environ.setdefault("MAGI_ATTENTION_WORKSPACE_BASE", "/tmp")

import torch
import torch.distributed as dist
import torch.distributed._functional_collectives as funcol
from torch import nn

from lightx2v.models.networks.magi2_s5000.config import ModelConfig, MoEConfig, TileIndexerConfig
from lightx2v.models.networks.magi2_s5000.distributed import psm
from lightx2v.models.networks.magi2_s5000.ops import mh_moe_router_logits, mh_moe_topk
from lightx2v.models.networks.magi2_s5000.ops.musa.embed_rows import embed_rows_
from lightx2v.models.networks.magi2_s5000.ops.common.norm_linear_rows import norm_linear_rows_
from lightx2v.models.networks.magi2_s5000.ops.common.permute_gate import permute_gate
from lightx2v.models.networks.magi2_s5000.ops.common.qk_norm_rope import qk_norm_rope
from lightx2v.models.networks.magi2_s5000.distributed.all_to_all import (
    batch_scatter_head_gather_seqlen,
    copy_rows_,
    graph_scatter_head_gather_seqlen,
    graph_scatter_seqlen_gather_head,
    rank_major_to_heads,
    scatter_seqlen_gather_head,
)
from lightx2v.models.networks.magi2_s5000.distributed.ulysses import ulysses_scheduler
from lightx2v.models.networks.magi2_s5000.ops.musa.mhc import split_ref_cp
from lightx2v.models.networks.magi2_s5000.model.magi2.quant.grouped_fp8_linear import Fp8GroupedLinear
from lightx2v.models.networks.magi2_s5000.common.section_timer import section
from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM

from ._common import MultiModalityRMSNorm, create_linear
from .activation import create_activation_func
from .element_wise_rope import ElementWiseFourierEmbed, ElementWiseFourierEmbed4Axis
from .enum import MLPActivationType, Modality
from .mhc import MHCHandler
from .modality_dispatcher import ModalityDispatcher
from .window_dsa import (
    IndexerProjections,
    PackedWindowDSAKey,
    TileIndexer,
    WindowDSAKey,
    packed_window_dsa_attention,
    rows_key,
    split_rows,
    split_rows_by_cost,
    rows_cost_report,
)

@dataclass
class VarlenHandler:
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    position = position.to(torch.float32) * 1000.0
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(start=0, end=half, dtype=torch.float32, device=position.device) / half)
    args = position[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


# Attention whose q heads do not split over the cp, by head count: its Ulysses groups and the groups across them
# (set_attention_row_groups). Ported from the online gaga4 model for CP over several nodes.
_head_row_groups: dict[int, tuple[dist.ProcessGroup, dist.ProcessGroup]] = {}


def set_attention_row_groups(heads: int, groups: Optional[tuple[dist.ProcessGroup, dist.ProcessGroup]]) -> None:
    """Attention of *heads* q heads splits them over each of ``groups[0]`` (Ulysses) and its query rows over each of
    ``groups[1]`` (the ranks at one place of every Ulysses group); None runs Ulysses over the whole cp. Two S5000
    nodes run the SR's 24 heads on cp 16 as 8 heads-ways in a node by 2 rows-ways across."""
    if groups is None:
        _head_row_groups.pop(heads, None)
    else:
        _head_row_groups[heads] = groups


def _attention_groups(heads: int) -> tuple[dist.ProcessGroup, Optional[dist.ProcessGroup]]:
    """The Ulysses group of attention of *heads* q heads and the group its query rows split across (None: the cp)."""
    return _head_row_groups.get(heads, (psm.get_parallel_group("cp"), None))


def attention_sinks_for_cp(attn_sinks: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """This rank's heads of the [sink_tokens, heads] sinks: of its Ulysses group's split."""
    if attn_sinks is None or psm.get_world_size("cp") <= 1:
        return attn_sinks
    group = _attention_groups(attn_sinks.shape[-1])[0]
    return torch.chunk(attn_sinks, chunks=dist.get_world_size(group), dim=-1)[dist.get_rank(group)].contiguous()


def check_even_ulysses_split() -> None:
    """The in-graph Ulysses / EP all-to-alls split by this rank's row count; the data proxy pads every sequence to
    EP_CP_PAD_ALIGN rows, so the split is even."""
    cp_split_sizes = ulysses_scheduler().cp_split_sizes
    if len(set(cp_split_sizes)) > 1:
        raise ValueError(f"Magi2 needs an even Ulysses split, got cp_split_sizes={cp_split_sizes}")


@dataclass
class AttentionConfig:
    hidden_size: int
    num_heads_q: int
    num_heads_kv: int
    head_dim: int
    params_dtype: torch.dtype
    num_modality: int
    num_layers: int
    attn_softcap: float = -1.0
    sink_token_num: int = 1
    gating_params_dtype: Optional[torch.dtype] = None


class Attention(nn.Module):
    def __init__(self, config: AttentionConfig):
        super().__init__()
        self.config = config
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, eps=1e-6, num_modality=config.num_modality)

        self.head_dim = config.head_dim
        self.num_heads_q = config.num_heads_q
        self.num_heads_kv = config.num_heads_kv
        self.q_size = self.num_heads_q * self.head_dim
        self.kv_size = self.num_heads_kv * self.head_dim

        self.gating_total_size = self.num_heads_q

        out_dim = self.q_size + self.kv_size * 2
        self.gating_dtype = config.gating_params_dtype or config.params_dtype
        self.linear_g = create_linear(
            config.hidden_size,
            self.gating_total_size,
            num_experts=config.num_modality,
            bias=False,
            dtype=self.gating_dtype,
            num_layers=config.num_layers,
        )

        self.linear_qkv = create_linear(
            config.hidden_size,
            out_dim,
            num_experts=config.num_modality,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
        )
        self.linear_proj = create_linear(
            self.q_size,
            config.hidden_size,
            bias=False,
            num_experts=config.num_modality,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
        )

        self.sinks = nn.Parameter(torch.empty(max(1, config.sink_token_num), config.num_heads_q, dtype=torch.float32))

        self.q_norm = MultiModalityRMSNorm(config.head_dim, num_modality=config.num_modality, out_dtype=torch.float32)
        self.k_norm = MultiModalityRMSNorm(config.head_dim, num_modality=config.num_modality, out_dtype=torch.float32)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        x = self.pre_norm(hidden_states, modality_dispatcher=modality_dispatcher)
        g = self.linear_g(x.to(self.gating_dtype), modality_dispatcher=modality_dispatcher)
        q, k, v = torch.split(
            self.linear_qkv(x, modality_dispatcher=modality_dispatcher), [self.q_size, self.kv_size, self.kv_size], dim=1
        )
        # Eager (MUSA) holds a local to the return: each goes once read, 4.4 GiB of a 30 s 25 fps base step's peak.
        del x

        q, k, v, g = self._prologue(q, k, v, g, rope, modality_dispatcher)
        out = self._core_attention(q, k, v, varlen_handler)
        del q, k, v

        if getattr(self.linear_proj, "fuse_attention_gate", False):
            out = modality_dispatcher._permute(out)
            return self.linear_proj.forward_gated(out, g, modality_dispatcher)
        out = self._epilogue(out, g, modality_dispatcher)
        return self.linear_proj(out, modality_dispatcher=modality_dispatcher)

    def _prologue(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        rope: torch.Tensor,
        modality_dispatcher: ModalityDispatcher,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Heads; q's and k's norm, inverse modality permutation and RoPE, each in one kernel."""
        rows = q.size(0)
        q = q.view(rows, self.num_heads_q, self.head_dim)
        k = k.view(rows, self.num_heads_kv, self.head_dim)
        v = v.view(rows, self.num_heads_kv, self.head_dim)
        g = g.view(rows, self.num_heads_q, 1).clone()
        q, k = (
            qk_norm_rope(
                t,
                modality_dispatcher.inv_permute_mapping,
                n.weight,
                modality_dispatcher.cu_group_sizes,
                n.weight_bias,
                n.eps,
                rope,
            ).unsqueeze(0)
            for t, n in ((q, self.q_norm), (k, self.k_norm))
        )
        v = modality_dispatcher._inv_permute(v).unsqueeze(0)
        return q, k, v, g

    def _epilogue(self, out: torch.Tensor, g: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        """The modality permutation, the sigmoid gate and the BF16 cast of the attention output in one pass; the
        sigmoid stays in torch."""
        gate = torch.sigmoid(g).view(-1, self.num_heads_q)
        return permute_gate(out.unsqueeze(0), modality_dispatcher.permute_mapping, gate)


# The compiled block passes ints, not modules or plans, and the compiled graph keeps them: a layer's indexer is its
# layer index (the same in every instance) into the indexers of the model whose forward runs, and the request's plan
# is the one that forward activated. The indexer's projections still go in as tensors: graph weight offload parks
# Parameters in host memory and loads only those the graph takes as inputs.
_active_window_dsa_key: Optional[PackedWindowDSAKey] = None
_active_tile_indexers: Optional[dict[int, TileIndexer]] = None
# MAGI2_ROWS_SPLIT=cost: split the query rows across nodes at equal attention work (split_rows_by_cost) instead of
# equal row counts; the bounds stay tile-aligned, so the output is the same. MAGI2_ROWS_SPLIT_LOG=1 prints them.
_ROWS_SPLIT = os.environ.get("MAGI2_ROWS_SPLIT", "rows")
_ROWS_SPLIT_LOG = os.environ.get("MAGI2_ROWS_SPLIT_LOG", "0") == "1"
# This rank's rows of the active plan and their bounds (split_rows), built by its first layer.
_active_rows: Optional[tuple[PackedWindowDSAKey, list[int]]] = None
_attend_events: list = []


@contextlib.contextmanager
def _window_dsa_scope(key: PackedWindowDSAKey, tile_indexers: dict[int, TileIndexer]) -> Iterator[None]:
    global _active_window_dsa_key, _active_tile_indexers, _active_rows
    _active_window_dsa_key, _active_tile_indexers = key, tile_indexers
    try:
        yield
    finally:
        _active_window_dsa_key, _active_tile_indexers, _active_rows = None, None, None
        if _attend_events:
            # MAGI2_ROWS_SPLIT_LOG: this rank's attention kernel time over the forward, from the first rank of each
            # node, to compare the nodes' shares.
            _attend_events[-1][1].synchronize()
            total = sum(start.elapsed_time(stop) for start, stop in _attend_events)
            if dist.get_rank() % 8 == 0:
                print(f"[rows split] rank {dist.get_rank()} attend {total:.0f} ms over {len(_attend_events)} layers", flush=True)
            _attend_events.clear()


def _move_rows(x: torch.Tensor, have: list[int], want: list[int], group: dist.ProcessGroup) -> torch.Tensor:
    """Rank i holds rows ``[have[i], have[i + 1])`` of a sequence as *x*; returns its rows ``[want[i], want[i + 1])``.
    Its own rows stay put, and only the others go point to point (online gaga4)."""
    i, n = dist.get_rank(group), dist.get_world_size(group)
    if have[i] <= want[i] and want[i + 1] <= have[i + 1]:
        own = x[want[i] - have[i] : want[i + 1] - have[i]]
        out = None
    else:
        out = x.new_empty(want[i + 1] - want[i], *x.shape[1:])
        lo, hi = max(have[i], want[i]), min(have[i + 1], want[i + 1])
        if hi > lo:
            out[lo - want[i] : hi - want[i]].copy_(x[lo - have[i] : hi - have[i]])
    ops = []
    for j in range(n):
        if j == i:
            continue
        peer = dist.get_global_rank(group, j)
        lo, hi = max(have[i], want[j]), min(have[i + 1], want[j + 1])
        if hi > lo:
            ops.append(dist.P2POp(dist.isend, x[lo - have[i] : hi - have[i]].contiguous(), peer, group))
        lo, hi = max(have[j], want[i]), min(have[j + 1], want[i + 1])
        if hi > lo:
            ops.append(dist.P2POp(dist.irecv, out[lo - want[i] : hi - want[i]], peer, group))
    for work in dist.batch_isend_irecv(ops) if ops else ():
        work.wait()
    return own if out is None else out


def _window_dsa_rows_attention(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, group: dist.ProcessGroup, attend
) -> torch.Tensor:
    """q / k / v hold the Ulysses group's rows, ``1 / n`` of the sequence, for the n ranks of the row *group*: this
    rank runs *attend* (q rows, whole k, whole v, their plan) on its :func:`split_rows` share of the query rows and
    gets back the output of the rows it held. The pack is one sample, as the SR's is (online gaga4)."""
    global _active_rows
    n, rows = dist.get_world_size(group), query.shape[0] * dist.get_world_size(group)
    halves = [j * query.shape[0] for j in range(n + 1)]
    if _active_rows is None:
        if len(_active_window_dsa_key.keys) != 1:
            raise NotImplementedError("window_dsa attention splits the query rows of a one-sample pack only")
        plan: WindowDSAKey = _active_window_dsa_key.keys[0]
        bounds = (split_rows_by_cost if _ROWS_SPLIT == "cost" else split_rows)(plan, rows, n)
        if _ROWS_SPLIT_LOG and dist.get_rank() == 0:
            even = split_rows(plan, rows, n)
            print(
                f"[rows split] {_ROWS_SPLIT}: bounds {bounds} {rows_cost_report(plan, rows, bounds)}; "
                f"row-count bounds {even} {rows_cost_report(plan, rows, even)}",
                flush=True,
            )
        i = dist.get_rank(group)
        _active_rows = PackedWindowDSAKey.single(rows_key(plan, bounds[i], bounds[i + 1])), bounds
    rows_plan, bounds = _active_rows
    with section("attn.rows_comm"):
        q = _move_rows(query, halves, bounds, group)
        k, v = (t.new_empty(rows, *t.shape[1:]) for t in (key, value))
        dist.all_gather_into_tensor(k, key, group=group)
        dist.all_gather_into_tensor(v, value, group=group)
    with section("attn.kernel"):
        if _ROWS_SPLIT_LOG:
            start, stop = PLATFORM.Event(enable_timing=True), PLATFORM.Event(enable_timing=True)
            start.record()
            out = attend(q, k, v, rows_plan)
            stop.record()
            _attend_events.append((start, stop))
        else:
            out = attend(q, k, v, rows_plan)
    del q, k, v
    with section("attn.rows_back"):
        return _move_rows(out, bounds, halves, group)


def magi2_window_dsa_attn_cp(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sink: torch.Tensor,
    proj_q: torch.Tensor,
    proj_q2: torch.Tensor,
    proj_k: torch.Tensor,
    proj_k2: torch.Tensor,
    indexer_key: int,
) -> torch.Tensor:
    """window_dsa attention of the active plan on this rank's [1, sequence, heads, dim] q / k / v, its Ulysses
    all-to-alls inside the op; the split is even (``check_even_ulysses_split``)."""
    if _active_window_dsa_key is None or _active_tile_indexers is None:
        raise RuntimeError("window_dsa attention runs inside Transformer.window_dsa_scope, which holds the plan")
    query, key, value = (t.squeeze(0).bfloat16() for t in (query, key, value))
    sink_or_none = attention_sinks_for_cp(None if sink.numel() == 0 else sink)
    group, row_group = _attention_groups(query.shape[1]) if psm.get_world_size("cp") > 1 else (None, None)
    cp_size = 1 if group is None else dist.get_world_size(group)
    split_sizes = [query.shape[0]] * cp_size
    head_offset = 0
    freed, gathered = [], []
    if cp_size > 1:
        # One at a time, each input's storage dropped once sent: Attention.forward never reads its q / k / v past this
        # op yet holds them through it, and one batched all-to-all would add its fused input and output, 13.7 GiB a
        # rank at once for a 30 s max-reference SR. Freeing the storage rather than the tensor is how FSDP2 drops an
        # unsharded parameter: a zero-byte storage is a supported transient state and every view of it stays valid
        # metadata. Only a whole storage goes, or the resize would take the rows a view's neighbours hold with it
        # (cudagraph_mode stays NONE for the SR).
        for t in (query, key, value):
            with section("attn.a2a_in"):
                gathered += batch_scatter_head_gather_seqlen([t], split_sizes, group)
            storage = t.untyped_storage()
            if storage.nbytes() == t.numel() * t.element_size():
                freed.append((storage, storage.nbytes()))
                storage.resize_(0)
        query, key, value = gathered
        head_offset = dist.get_rank(group) * query.shape[1]
    query, key, value = (t.contiguous() for t in (query, key, value))
    indexer, projections = _active_tile_indexers[indexer_key], IndexerProjections(proj_q, proj_q2, proj_k, proj_k2)

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, plan: PackedWindowDSAKey) -> torch.Tensor:
        return packed_window_dsa_attention(q, k, v, sink_or_none, plan, indexer, head_offset, projections)

    if row_group is None:
        with section("attn.kernel"):
            output = attend(query, key, value, _active_window_dsa_key)
    else:
        output = _window_dsa_rows_attention(query, key, value, row_group, attend)
    if cp_size > 1:
        with section("attn.a2a_out"):
            output = rank_major_to_heads(scatter_seqlen_gather_head(output, split_sizes, group), cp_size)
    # The gathered copies go first, or the two sets overlap: 4.6 GiB a rank for a 30 s max-reference SR.
    query = key = value = None
    gathered.clear()
    # Their size, not their data, comes back. Dynamo rewrites a resize it traces into inductor.resize_storage_bytes_
    # and functionalizes it, so a compiled caller would know these buffers are gone; this op is opaque to it, and a
    # graph that hands a dead input's buffer on to a later tensor finds a storage of size 0. Drop this once it traces.
    for storage, nbytes in freed:
        storage.resize_(nbytes)
    return output


class WindowDSAAttention(Attention):
    def __init__(self, config: AttentionConfig, tile_indexer_config: TileIndexerConfig) -> None:
        super().__init__(config)
        self.tile_indexer = TileIndexer(config.num_heads_q, config.head_dim, tile_indexer_config)
        # The layer index, set by Transformer.
        self._indexer_key: Optional[int] = None

    def _core_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, varlen_handler: VarlenHandler
    ) -> torch.Tensor:
        return magi2_window_dsa_attn_cp(q, k, v, self.sinks, *self.tile_indexer.projections(), self._indexer_key)


class DevDenseAttention(Attention):
    """Dense attention of the released bf16 checkpoint: no tile indexer, no window_dsa plan."""

    def _core_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, varlen_handler: VarlenHandler
    ) -> torch.Tensor:
        from lightx2v.models.networks.magi2_s5000.model.magi2.dev_bf16 import magi2_dense_attn_cp

        return magi2_dense_attn_cp(q, k, v, self.sinks)


@dataclass
class MLPConfig:
    hidden_size: int
    intermediate_size: int
    activation_type: MLPActivationType
    params_dtype: torch.dtype
    num_modality: int = 1
    num_layers: int = 1
    gated_act: bool = False


def _fusable_swiglu7_pair(up_gate: nn.Module, down: nn.Module) -> bool:
    """Whether a W8A8 SwiGLU7 pair may run as ``down.forward_gate_up_swiglu7`` once its Gate/Up packs."""
    return (
        isinstance(up_gate, Fp8GroupedLinear)
        and isinstance(down, Fp8GroupedLinear)
        and down.fuses_swiglu7()
        and down.fused_hidden_fits()
    )


class MLP(nn.Module):
    def __init__(self, config: MLPConfig) -> None:
        super().__init__()
        self.config = config
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=config.num_modality)
        intermediate_size_up = config.intermediate_size * 2 if config.gated_act else config.intermediate_size
        self.up_gate_proj = create_linear(
            config.hidden_size,
            intermediate_size_up,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
            num_experts=config.num_modality,
        )
        self.down_proj = create_linear(
            config.intermediate_size,
            config.hidden_size,
            bias=False,
            dtype=config.params_dtype,
            num_layers=config.num_layers,
            num_experts=config.num_modality,
        )
        self.activation_func = create_activation_func(config.activation_type)
        self._swiglu7 = config.activation_type == MLPActivationType.SWIGLU7
        self._up_gate_packed = False

    def prepare_for_inference(self) -> bool:
        """Reorder the loaded W8A8 Gate/Up weight in place for the device's fused Gate/Up GEMM, where it has one: it
        applies SwiGLU7 and the down projection's quantizer in its epilogue, so neither the (rows, 2 * intermediate)
        pre-activation nor the BF16 hidden is ever written, and the whole pass peaks below the layer's attention
        (at a 30 s 1440p base step's 68k rows a rank, +2.1 GiB: the unfused pair takes +9.3 GiB on an H200, the
        row-chunked pair +2.7 GiB and 11% longer on an RTX 4090).
        Only that kernel reads the weight from then on, so only a model that never takes LoRA may call this, and the
        linears must stay free of the hooks the fused path skips. Reports whether the MLP takes the fused path."""
        if self._swiglu7 and _fusable_swiglu7_pair(self.up_gate_proj, self.down_proj) and self.up_gate_proj.pack_up_gate():
            self.down_proj.prepare_fused_hidden()
            self._up_gate_packed = True
        return self._up_gate_packed

    def forward(self, x: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        """Use the fused W8A8 path where supported."""
        x = self.pre_norm(x, modality_dispatcher=modality_dispatcher)
        if self._up_gate_packed:
            return self.down_proj.forward_gate_up_swiglu7(x, self.up_gate_proj, modality_dispatcher)
        x = self.activation_func(self.up_gate_proj(x, modality_dispatcher=modality_dispatcher))
        return self.down_proj(x, modality_dispatcher=modality_dispatcher)

@dataclass
class CoreMultiHeadMoEConfig:
    hidden_size: int
    num_heads: int
    num_experts: int
    top_k: int
    expert_intermediate_size: int
    num_layers: int
    params_dtype: torch.dtype
    score_func: str = "sigmoid"
    route_norm: bool = True
    route_scale: float = 1.0
    core_mh_moe_backend: str = "triton"
    up_gate_layout: Optional[str] = None
    recompute_once_in_bwd: bool = True

    @property
    def is_fused_up_gate(self) -> bool:
        return self.up_gate_layout is not None


def _a2a_even(tensor: torch.Tensor, group: dist.ProcessGroup) -> torch.Tensor:
    """[E, rows, ...] -> [E, rows, ...]: chunk i to rank i, chunk j from rank j, as the MoE dispatch's functional
    all-to-all (faster on S5000's MCCL than ``dist.all_to_all_single``: 7.5 ms against ~5 a 10 s SR layer)."""
    world = tensor.shape[0]
    out = funcol.all_to_all_single(tensor.flatten(0, 1), [tensor.shape[1]] * world, [tensor.shape[1]] * world, group)
    out = out.wait() if isinstance(out, funcol.AsyncCollectiveTensor) else out
    return out.view(tensor.shape)


# MAGI2_MOE_BALANCE (default on): MoE heads that do not divide over the EP ranks are dealt so every rank works the
# same: with H = full * E + rem heads and E % rem == 0, rank r takes heads [r * full, (r + 1) * full) whole and
# head full * E + r // (E / rem) for its (r % (E / rem))-th share of the tokens. Padding the heads to a multiple of E
# instead (12 SR heads -> 16 over 8 ranks) left ranks 6 and 7 holding zero experts and idle through every SR MoE
# layer while ranks 0-5 ran two heads (S5000 10 s SR: 2.1 s a step of routed experts on ranks 0-5, none on 6-7).
# A rank holds as many heads' experts either way; the checkpoint keeps the padded layout and the loader reads each
# rank's heads from the ranks that stored them (checkpointing.load_state_dict_from_checkpoint).
_MOE_BALANCE = os.environ.get("MAGI2_MOE_BALANCE", "1") == "1"

# Routed intermediates hold tokens x local heads x top_k rows (400B W8A8: 2.5 KB fp8 each, 9.8 GiB at 40 s on 8x5090).
MOE_CHUNK_TOKENS = 32768
# Each chunk reruns routing and pads every expert's last tile: two chunks slow a 10 s request's MoE by ~12%
# while its unchunked intermediates (3.2 GiB) fit, so only long sequences are chunked. An expert kernel with a
# bound on its routed rows takes as many of the router's chunks at once as fit in it (the Triton W8A8 kernels stage
# their rows in chunks themselves and take every one): a 10 s MoE SR layer's 19 chunks cost an H200's W8A8
# experts 22% over one pass, an S5000's 49%.
# MAGI2_MOE_CHUNK_ABOVE (diagnostic): override the token count above which the router chunks.
MOE_CHUNK_ABOVE_TOKENS = int(os.environ.get("MAGI2_MOE_CHUNK_ABOVE", 3 * MOE_CHUNK_TOKENS))


class CoreMultiHeadMoE(nn.Module):
    def __init__(self, config: CoreMultiHeadMoEConfig) -> None:
        super().__init__()
        if config.hidden_size % config.num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")
        self.config = config
        self.num_heads = config.num_heads
        self.num_experts = config.num_experts
        self.topk = config.top_k
        self.d_head = config.hidden_size // config.num_heads
        self.d_expert = config.expert_intermediate_size
        self.flatten_num_experts = self.num_heads * self.num_experts
        self.ep_size = psm.get_world_size("ep")

        # The balanced layout (see _MOE_BALANCE): (full, rem, shares) and, per local head slot, where the padded
        # checkpoint stores that head: (EP rank, slot).
        self.balance: Optional[tuple[int, int, int]] = None
        self.slot_sources: Optional[list[tuple[int, int]]] = None
        full, rem = divmod(self.num_heads, max(self.ep_size, 1))
        if _MOE_BALANCE and self.ep_size > 1 and rem and full >= 1 and self.ep_size % rem == 0:
            import math

            shares = self.ep_size // rem
            ep_rank = psm.get_local_rank("ep")
            padded_local = math.ceil(self.num_heads / self.ep_size)
            heads = [ep_rank * full + i for i in range(full)] + [full * self.ep_size + ep_rank // shares]
            self.balance = (full, rem, shares)
            self.slot_sources = [(h // padded_local, h % padded_local) for h in heads]
            self.padded_num_heads = padded_local * self.ep_size
            self.ep_pad_heads = 0
            self.has_real_moe_heads = True
        elif self.ep_size > 1 and self.num_heads % self.ep_size != 0:
            # Otherwise pad to the next multiple: ranks beyond the real head range hold dummy (zero) weights and
            # take part in the all-to-all but produce discarded output.
            import math

            self.padded_num_heads = math.ceil(self.num_heads / self.ep_size) * self.ep_size
            self.ep_pad_heads = self.padded_num_heads - self.num_heads
            ep_rank = psm.get_local_rank("ep")
            real_heads_end = self.num_heads
            my_head_start = ep_rank * (self.padded_num_heads // self.ep_size)
            self.has_real_moe_heads = my_head_start < real_heads_end
        else:
            self.padded_num_heads = self.num_heads
            self.ep_pad_heads = 0
            self.has_real_moe_heads = True

        if self.ep_pad_heads > 0:
            self.register_buffer(
                "_ep_pad_zeros", torch.zeros(1, self.ep_pad_heads, self.d_head, dtype=config.params_dtype), persistent=False
            )

        self.local_num_heads = self.padded_num_heads // self.ep_size
        self.local_flatten_num_experts = self.local_num_heads * self.num_experts
        if self.ep_size > 1 and psm.get_parallel_group("ep") is None:
            raise RuntimeError(f"Magi2 EP group is not initialized but ep_size={self.ep_size}")

        self.gate = nn.Parameter(torch.empty(self.local_flatten_num_experts, self.d_head, dtype=torch.float32))
        if config.is_fused_up_gate:
            self.W_upgate = nn.Parameter(
                torch.empty(self.local_flatten_num_experts, self.d_expert * 2, self.d_head, dtype=config.params_dtype)
            )
            self.W_down = nn.Parameter(
                torch.empty(self.local_flatten_num_experts, self.d_head, self.d_expert, dtype=config.params_dtype)
            )
        else:
            self.W_gate = nn.Parameter(
                torch.empty(self.local_flatten_num_experts, self.d_head, self.d_expert, dtype=config.params_dtype)
            )
            self.W_up = nn.Parameter(
                torch.empty(self.local_flatten_num_experts, self.d_head, self.d_expert, dtype=config.params_dtype)
            )
            self.W_down = nn.Parameter(
                torch.empty(self.local_flatten_num_experts, self.d_expert, self.d_head, dtype=config.params_dtype)
            )
        self.router = nn.Module()
        self.router.register_buffer("expert_bias", torch.zeros(self.local_flatten_num_experts, dtype=torch.float32))
        self.router.register_buffer("expert_bias_ema", torch.zeros(self.local_flatten_num_experts, dtype=torch.float32))

        if not self.has_real_moe_heads:
            with torch.no_grad():
                self.gate.zero_()
                self.W_down.zero_()
                if config.is_fused_up_gate:
                    self.W_upgate.zero_()
                else:
                    self.W_gate.zero_()
                    self.W_up.zero_()

    def _route(
        self, x_heads: torch.Tensor, gate: torch.Tensor, expert_bias: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_heads = x_heads.size(1)
        gate = gate.view(num_heads, self.num_experts, self.d_head).float()
        router_logits = mh_moe_router_logits(x_heads, gate)
        bias = self.router.expert_bias if expert_bias is None else expert_bias
        expert_bias = bias.view(num_heads, self.num_experts).to(x_heads.device)
        topk_probs, topk_indices = mh_moe_topk(
            router_logits,
            self.topk,
            score_func=self.config.score_func,
            expert_bias=expert_bias,
            route_norm=self.config.route_norm,
        )
        topk_probs = topk_probs * self.config.route_scale
        return topk_probs, topk_indices

    def _routed_forward(
        self,
        x_heads: torch.Tensor,
        gate: torch.Tensor,
        expert_forward: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        *,
        expert_rows: Optional[int] = None,
        expert_bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Route [tokens, local heads, d_head], already EP-dispatched by :meth:`forward`, through a format-specific
        expert kernel; ``expert_rows``: the most routed rows (tokens x local heads x top_k) the kernel takes at once
        (default: one router chunk's, see :data:`MOE_CHUNK_ABOVE_TOKENS`)."""
        if not self.has_real_moe_heads:
            return torch.zeros_like(x_heads)
        if x_heads.shape[0] > MOE_CHUNK_ABOVE_TOKENS:
            chunks = x_heads.split(MOE_CHUNK_TOKENS)
            chunk_rows = MOE_CHUNK_TOKENS * x_heads.shape[1] * self.topk
            per_call = max(1, (expert_rows or chunk_rows) // chunk_rows)
            outputs = []
            for first in range(0, len(chunks), per_call):
                routed = [self._route(chunk, gate=gate, expert_bias=expert_bias) for chunk in chunks[first : first + per_call]]
                if len(routed) > 1:
                    probs, indices = zip(*routed)
                    routed = [(torch.cat(probs, dim=1), torch.cat(indices, dim=1))]
                tokens = x_heads[first * MOE_CHUNK_TOKENS : (first + per_call) * MOE_CHUNK_TOKENS]
                outputs.append(expert_forward(tokens, *routed[0]))
            return outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        return expert_forward(x_heads, *self._route(x_heads, gate=gate, expert_bias=expert_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_heads = x.view(-1, self.num_heads, self.d_head)
        if self.balance is not None:
            return self._balanced_forward(x_heads).reshape(-1, self.num_heads * self.d_head)
        if self.ep_pad_heads > 0:
            x_heads = torch.cat([x_heads, self._ep_pad_zeros.to(x_heads.device).expand(x_heads.shape[0], -1, -1)], dim=1)
        if self.ep_size > 1:
            # Each EP rank owns a slice of the heads: (S, H) -> (ep * S, H / ep) and back, in the compiled graph.
            ep_group, seq = psm.get_parallel_group("ep"), x.shape[0]
            split_sizes = [seq] * self.ep_size
            (dispatched,) = graph_scatter_head_gather_seqlen([x_heads], split_sizes, ep_group)
            out = self._moe_op(dispatched)
            # The experts have read their input: 2.0 GiB a rank for a 30 s SR, otherwise alive through the way back
            # when the block runs eager.
            dispatched = None
            out = graph_scatter_seqlen_gather_head(out, split_sizes, seq, ep_group)
        else:
            out = self._moe_op(x_heads)
        return out[:, : self.num_heads].reshape(-1, self.num_heads * self.d_head)

    def _balanced_forward(self, x_heads: torch.Tensor) -> torch.Tensor:
        """[S, H, d_head] through the balanced layout: one even all-to-all sends rank r, of every rank's tokens, its
        whole heads and its share of its split head, and one brings the outputs back. Every (token, head) row goes
        through the same routing and experts as with padded heads, only on another rank."""
        E, (full, rem, shares) = self.ep_size, self.balance
        S, H, d = x_heads.shape
        pad = -S % shares
        if pad:
            x_heads = torch.cat([x_heads, x_heads.new_zeros(pad, H, d)])
        St = S + pad
        Sp = St // shares
        group = psm.get_parallel_group("ep")
        rows = full * St + Sp
        send = x_heads.new_empty(E, rows, d)
        copy_rows_(send[:, : full * St].view(E, full, St, d), x_heads[:, : full * E].view(St, E, full, d).permute(1, 2, 0, 3))
        copy_rows_(send[:, full * St :].view(rem, shares, Sp, d), x_heads[:, full * E :].view(shares, Sp, rem, d).permute(2, 0, 1, 3))
        x_heads = None
        recv = _a2a_even(send, group)
        send = None
        # The whole heads of every rank's tokens, rank-major as the padded dispatch lays them, and the split head's.
        if full == 1:
            # One head each: both go through the experts in one pass, each row routed by its own head.
            x_both = recv.new_empty(E * (St + Sp), 1, d)
            copy_rows_(x_both[: E * St, 0].view(E, St, d), recv[:, :St])
            copy_rows_(x_both[E * St :, 0].view(E, Sp, d), recv[:, St:])
            recv = None
            out_both = self._moe_op_split(x_both, E * St)
            x_both = None
            out_full, out_split = out_both[: E * St], out_both[E * St :]
        else:
            out_both = None
            x_full = recv[:, : full * St].view(E, full, St, d).permute(0, 2, 1, 3).reshape(E * St, full, d)
            x_split = recv[:, full * St :].reshape(E * Sp, 1, d)
            recv = None
            out_full = self._moe_op(x_full, slots=(0, full))
            x_full = None
            out_split = self._moe_op(x_split, slots=(full, 1))
            x_split = None
        back = out_full.new_empty(E, rows, d)
        copy_rows_(back[:, : full * St].view(E, full, St, d), out_full.view(E, St, full, d).permute(0, 2, 1, 3))
        copy_rows_(back[:, full * St :], out_split.view(E, Sp, d))
        out_full = out_split = out_both = None
        ret = _a2a_even(back, group)
        back = None
        out = ret.new_empty(St, H, d)
        copy_rows_(out[:, : full * E].view(St, E, full, d), ret[:, : full * St].view(E, full, St, d).permute(2, 0, 1, 3))
        copy_rows_(out[:, full * E :].view(shares, Sp, rem, d), ret[:, full * St :].view(rem, shares, Sp, d).permute(1, 2, 0, 3))
        return out[:S] if pad else out

    def _moe_op_split(self, x: torch.Tensor, boundary: int) -> torch.Tensor:
        """[T, 1, d_head], rows before ``boundary`` through slot 0's experts and the rest through slot 1's, in one
        expert pass; the W8A8 subclass supplies it."""
        raise NotImplementedError("magi2 runs its routed experts in W8A8 (QuantCoreMultiHeadMoE)")

    def _moe_op(self, x: torch.Tensor, slots: Optional[tuple[int, int]] = None) -> torch.Tensor:
        """The MoE custom op on [tokens, local heads, d_head], or with ``slots`` = (first, count) on that many local
        head slots' experts; the W8A8 subclass supplies it."""
        raise NotImplementedError("magi2 runs its routed experts in W8A8 (QuantCoreMultiHeadMoE)")


@dataclass
class MultiHeadMoELayerConfig:
    hidden_size: int
    num_modality: int
    num_layers: int
    activation_type: MLPActivationType
    params_dtype: torch.dtype
    shared_expert_intermediate_sizes: int
    modality_specific_expert_intermediate_sizes: int
    shared_expert_params_dtype: torch.dtype
    split_merge_intermediate_size: Optional[int]
    moe_config: MoEConfig


class MultiHeadMoELayer(nn.Module):
    def __init__(self, config: MultiHeadMoELayerConfig) -> None:
        super().__init__()
        self.config = config
        moe_hidden_size = config.split_merge_intermediate_size or config.hidden_size
        self.moe_mlp = CoreMultiHeadMoE(
            CoreMultiHeadMoEConfig(
                hidden_size=moe_hidden_size,
                num_heads=config.moe_config.num_heads,
                num_experts=config.moe_config.num_experts,
                top_k=config.moe_config.top_k,
                expert_intermediate_size=config.moe_config.expert_intermediate_size,
                num_layers=config.num_layers,
                params_dtype=config.params_dtype,
                score_func=config.moe_config.score_func,
                route_norm=config.moe_config.route_norm,
                route_scale=config.moe_config.route_scale,
                core_mh_moe_backend=config.moe_config.core_mh_moe_backend,
                up_gate_layout=getattr(config.moe_config, "up_gate_layout", None),
            )
        )
        self.is_swiglu = config.activation_type in [MLPActivationType.SWIGLU7, MLPActivationType.NATIVE_SWIGLU]
        self.activation_func = create_activation_func(config.activation_type)
        self.shared_expert_fc1, self.shared_expert_fc2 = self._create_shared_expert_pair(
            config, config.shared_expert_intermediate_sizes, num_modality=1
        )
        self.modality_specific_shared_expert_fc1, self.modality_specific_shared_expert_fc2 = self._create_shared_expert_pair(
            config, config.modality_specific_expert_intermediate_sizes, num_modality=config.num_modality
        )
        self.pre_norm = MultiModalityRMSNorm(config.hidden_size, num_modality=config.num_modality)
        mid = config.split_merge_intermediate_size or config.hidden_size
        self.split_linear = create_linear(
            config.hidden_size, mid, num_layers=config.num_layers, dtype=config.shared_expert_params_dtype, bias=False
        )
        self.merge_linear = create_linear(
            mid, config.hidden_size, num_layers=config.num_layers, dtype=config.shared_expert_params_dtype, bias=False
        )
        self._shared_experts_packed = False

    def prepare_for_inference(self) -> bool:
        """:meth:`MLP.prepare_for_inference` for both shared expert pairs, which take the fused path together or not
        at all."""
        pairs = (
            (self.shared_expert_fc1, self.shared_expert_fc2),
            (self.modality_specific_shared_expert_fc1, self.modality_specific_shared_expert_fc2),
        )
        if self.config.activation_type != MLPActivationType.SWIGLU7 or not all(
            _fusable_swiglu7_pair(fc1, fc2) for fc1, fc2 in pairs
        ):
            return False
        packed = [fc1.pack_up_gate() for fc1, _ in pairs]
        if packed[0] != packed[1]:
            raise RuntimeError(f"Only one shared expert pair packed its Gate/Up weight: {packed}")
        if packed[0]:
            for _, fc2 in pairs:
                fc2.prepare_fused_hidden()
        self._shared_experts_packed = packed[0]
        return self._shared_experts_packed

    @staticmethod
    def _create_shared_expert_pair(
        config: MultiHeadMoELayerConfig, intermediate_size: int, num_modality: int = 1
    ) -> tuple[nn.Module, nn.Module]:
        factor = 2 if config.activation_type in [MLPActivationType.SWIGLU7] else 1
        fc1 = create_linear(
            config.hidden_size,
            intermediate_size * factor,
            num_layers=config.num_layers,
            dtype=config.shared_expert_params_dtype,
            num_experts=num_modality,
            bias=False,
        )
        fc2 = create_linear(
            intermediate_size,
            config.hidden_size,
            num_layers=config.num_layers,
            dtype=config.shared_expert_params_dtype,
            num_experts=num_modality,
            bias=False,
        )
        return fc1, fc2

    def _shared_expert_forward(self, norm_output: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        if self._shared_experts_packed:
            x1 = self.shared_expert_fc2.forward_gate_up_swiglu7(norm_output, self.shared_expert_fc1)
            return x1 + self.modality_specific_shared_expert_fc2.forward_gate_up_swiglu7(
                norm_output, self.modality_specific_shared_expert_fc1, modality_dispatcher
            )
        x1 = self.shared_expert_fc1(norm_output)
        x2 = self.modality_specific_shared_expert_fc1(norm_output, modality_dispatcher=modality_dispatcher)
        x = torch.concat([x1, x2], dim=-1)
        x = self.activation_func(x)
        x1, x2 = x.split(
            [self.config.shared_expert_intermediate_sizes, self.config.modality_specific_expert_intermediate_sizes], dim=-1
        )
        x1 = self.shared_expert_fc2(x1)
        x2 = self.modality_specific_shared_expert_fc2(x2.contiguous(), modality_dispatcher=modality_dispatcher)
        return x1 + x2

    def forward(self, hidden_states: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> torch.Tensor:
        norm_output = self.pre_norm(hidden_states, modality_dispatcher=modality_dispatcher)
        moe_input = self.split_linear(norm_output)
        moe_out = self.moe_mlp(moe_input)
        # Eager (MUSA) would otherwise hold it through the shared experts.
        del moe_input
        moe_out = self.merge_linear(moe_out)
        return moe_out + self._shared_expert_forward(norm_output, modality_dispatcher)


@dataclass
class AdapterConfig:
    hidden_size: int
    num_attention_heads: int
    text_in_channels: int
    video_in_channels: int
    audio_in_channels: int
    virtual_width_factor: int = 1
    use_multimodal_rope: bool = False


class PreAdapter(nn.Module):
    def __init__(self, config: AdapterConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter_dim = config.hidden_size * config.virtual_width_factor
        self.video_embedder = nn.Linear(config.video_in_channels, self.adapter_dim, bias=True, dtype=torch.float32)
        self.text_embedder = nn.Linear(config.text_in_channels, self.adapter_dim, bias=True, dtype=torch.float32)
        self.audio_embedder = nn.Linear(config.audio_in_channels, self.adapter_dim, bias=True, dtype=torch.float32)
        # Set by ``reset_text_projection_cache`` for the span of one request; see ``_project_text``.
        self.cache_text_projection = False
        self._text_cache: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
        rope_dim = config.hidden_size // config.num_attention_heads
        if config.use_multimodal_rope:
            self.rope = ElementWiseFourierEmbed4Axis(rope_dim, learnable=False)
        else:
            self.rope = ElementWiseFourierEmbed(rope_dim, in_pixels=False, learnable=False)

    def forward(
        self,
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        video_idx: torch.Tensor,
        audio_idx: torch.Tensor,
        text_idx: torch.Tensor,
        time_idx: torch.Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Every row's fp32 embedding, rounded once to ``dtype``. The audio and video rows, most of a long sequence,
        embed straight into the output, so their fp32 embedding never exists whole."""
        rope = self.rope(coords_mapping)
        output_x = torch.zeros(x.shape[0], self.adapter_dim, device=x.device, dtype=dtype)
        output_x.index_copy_(0, text_idx, self._project_text(x, text_idx, time_idx).to(dtype))
        embed_rows_(output_x, x, audio_idx, self.audio_embedder.weight, self.audio_embedder.bias)
        embed_rows_(output_x, x, video_idx, self.video_embedder.weight, self.video_embedder.bias, *self._video_extra())
        return output_x, rope

    def _video_extra(self) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """An fp32 row added to the video embedding of the rows a bool mask over ``x`` marks, or none."""
        return None, None

    def reset_text_projection_cache(self, enable: bool = False) -> None:
        """Start a request. The cache is only valid while its text features stay fixed, so the caller must call
        this for every request, and must not enable it when they do not."""
        self.cache_text_projection = enable
        self._text_cache = None

    def _project_text(self, x: torch.Tensor, text_idx: torch.Tensor, time_idx: torch.Tensor) -> torch.Tensor:
        """Project the text rows, reusing the previous denoising step's result for all but the time tokens.

        Within a request only the time tokens' features change, so the FP32 projection of the prompt, which is most
        of the rows, runs once instead of once per step. The prompt rows are reused bit-exactly; the time rows,
        projected on their own, can round differently from the full GEMM.
        """
        text = x.index_select(0, text_idx)[:, : self.config.text_in_channels]
        if not self.cache_text_projection:
            return self.text_embedder(text)
        if self._text_cache is None:
            is_time = torch.isin(text_idx, time_idx)
            # One host sync per request to split the rows; the cached hits below stay fully on device.
            static, dynamic = (~is_time).nonzero().flatten(), is_time.nonzero().flatten()
            projected = self.text_embedder(text)
            self._text_cache = (static, dynamic, projected.index_select(0, static))
            return projected
        static, dynamic, cached = self._text_cache
        if text.shape[0] != static.numel() + dynamic.numel():
            raise RuntimeError("text rows changed within a request; call reset_text_projection_cache()")
        projected = cached.new_empty(text.shape[0], cached.shape[1])
        projected.index_copy_(0, static, cached)
        if dynamic.numel():
            projected.index_copy_(0, dynamic, self.text_embedder(text.index_select(0, dynamic)))
        return projected


class PostAdapter(nn.Module):
    def __init__(self, config: AdapterConfig) -> None:
        super().__init__()
        self.config = config
        self.adapter_dim = config.hidden_size * config.virtual_width_factor
        self.final_norm_video = MultiModalityRMSNorm(self.adapter_dim)
        self.final_norm_audio = MultiModalityRMSNorm(self.adapter_dim)
        self.final_linear_video = nn.Linear(self.adapter_dim, config.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(self.adapter_dim, config.audio_in_channels, bias=False, dtype=torch.float32)
        self.final_out_dim = max(config.video_in_channels, config.audio_in_channels)

    def forward(self, x: torch.Tensor, video_idx: torch.Tensor, audio_idx: torch.Tensor) -> torch.Tensor:
        """Each modality's final norm and linear fuse into ``x_out``'s rows: the wide fp32 normed input never exists."""
        x_out = torch.zeros(x.shape[0], self.final_out_dim, device=x.device, dtype=torch.float32)
        self._final_norm_linear(x_out, x, video_idx, self.final_norm_video, self.final_linear_video)
        self._final_norm_linear(x_out, x, audio_idx, self.final_norm_audio, self.final_linear_audio)
        return x_out

    def _final_norm_linear(
        self, x_out: torch.Tensor, x: torch.Tensor, idx: torch.Tensor, norm: MultiModalityRMSNorm, linear: nn.Linear
    ) -> None:
        """``x_out[idx, :N] = linear(rms_norm(x[idx]))``. Norm and linear weights are each read once: under SimpleFSDP
        every read is an all-gather, and cp ranks hold different row counts."""
        n = linear.out_features
        norm_linear_rows_(x_out[:, :n], x, idx, norm.weight, linear.weight, eps=norm.eps, weight_bias=norm.weight_bias)


def build_attention_config(model_config: ModelConfig, num_modality: int) -> AttentionConfig:
    return AttentionConfig(
        hidden_size=model_config.hidden_size,
        num_heads_q=model_config.num_heads_q,
        num_heads_kv=model_config.num_heads_kv,
        head_dim=model_config.head_dim,
        params_dtype=model_config.params_dtype,
        num_modality=num_modality,
        num_layers=model_config.num_layers,
        attn_softcap=model_config.attn_softcap,
        sink_token_num=model_config.attn_sinks.sink_token_num,
        gating_params_dtype=model_config.attn_gating.gating_params_dtype,
    )


class TransFormerLayer(nn.Module):
    def __init__(self, model_config: ModelConfig, layer_idx: int) -> None:
        super().__init__()
        num_modality = 3 if layer_idx in model_config.mm_layers else 1
        self.config_mhc = model_config.mhc_config
        self.attention = self._build_attention(model_config, num_modality)
        activation_type = MLPActivationType(model_config.layer_activation_types.get(layer_idx, model_config.activation_type))
        gated_act = activation_type in [MLPActivationType.SWIGLU7, MLPActivationType.NATIVE_SWIGLU]
        if layer_idx in model_config.moe_config.moe_layers:
            moe_cfg = model_config.moe_config
            self.mlp = MultiHeadMoELayer(
                MultiHeadMoELayerConfig(
                    hidden_size=model_config.hidden_size,
                    num_modality=3,
                    num_layers=model_config.num_layers,
                    activation_type=activation_type,
                    params_dtype=model_config.params_dtype,
                    shared_expert_intermediate_sizes=moe_cfg.shared_expert_intermediate_size,
                    modality_specific_expert_intermediate_sizes=moe_cfg.modality_specific_expert_intermediate_size,
                    shared_expert_params_dtype=torch.bfloat16,
                    split_merge_intermediate_size=moe_cfg.split_merge_intermediate_size,
                    moe_config=moe_cfg,
                )
            )
        else:
            intermediate_size = (
                int(model_config.hidden_size * model_config.intermediate_factor * 2 / 3) // 128 * 128
                if gated_act
                else int(model_config.hidden_size * model_config.intermediate_factor)
            )
            self.mlp = MLP(
                MLPConfig(
                    hidden_size=model_config.hidden_size,
                    intermediate_size=intermediate_size,
                    activation_type=activation_type,
                    params_dtype=model_config.params_dtype,
                    num_modality=num_modality,
                    num_layers=model_config.num_layers,
                    gated_act=gated_act,
                )
            )
        self._init_mhc(model_config, num_modality)

    def _build_attention(self, model_config: ModelConfig, num_modality: int) -> Attention:
        if model_config.tile_indexer_config is None:
            # The released bf16 checkpoint has no tile indexer: dense attention in every layer.
            return DevDenseAttention(build_attention_config(model_config, num_modality))
        return WindowDSAAttention(build_attention_config(model_config, num_modality), model_config.tile_indexer_config)

    def _init_mhc(self, model_config: ModelConfig, num_modality: int) -> None:
        n = self.config_mhc.num_stream
        c = model_config.hidden_size
        dtype = torch.float32
        self.mhc_alpha_pre_attn = nn.Parameter(torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype))
        self.mhc_alpha_post_attn = nn.Parameter(torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype))
        self.mhc_alpha_res_attn = nn.Parameter(torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype))
        self.mhc_alpha_pre_mlp = nn.Parameter(torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype))
        self.mhc_alpha_post_mlp = nn.Parameter(torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype))
        self.mhc_alpha_res_mlp = nn.Parameter(torch.full((1,), float(self.config_mhc.alpha_init), dtype=dtype))
        self.mhc_bias_pre_attn = nn.Parameter(torch.empty(n, dtype=dtype))
        self.mhc_bias_post_attn = nn.Parameter(torch.empty(n, dtype=dtype))
        self.mhc_bias_pre_mlp = nn.Parameter(torch.empty(n, dtype=dtype))
        self.mhc_bias_post_mlp = nn.Parameter(torch.empty(n, dtype=dtype))
        self.mhc_bias_res_attn = nn.Parameter(torch.empty(n, n, dtype=dtype))
        self.mhc_bias_res_mlp = nn.Parameter(torch.empty(n, n, dtype=dtype))
        self.mhc_phi_fused_attn = nn.Parameter(torch.empty(n * c, n + n + (n * n), dtype=dtype))
        self.mhc_phi_fused_mlp = nn.Parameter(torch.empty(n * c, n + n + (n * n), dtype=dtype))
        self.mhc_norm = MultiModalityRMSNorm(c * n, num_modality=num_modality, out_dtype=dtype)
        self.mhc_handler = MHCHandler(
            n_stream=n, hidden_size=c, use_legacy_sinkhorn_softmax=self.config_mhc.use_legacy_sinkhorn_softmax
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rope: torch.Tensor,
        varlen_handler: VarlenHandler,
        modality_dispatcher: ModalityDispatcher,
    ) -> torch.Tensor:
        n = self.config_mhc.num_stream
        s = hidden_states.reshape(hidden_states.shape[0], n, -1)
        assert s.is_contiguous()

        probe = bool(_DUMP_LAYERS_DIR) and LAYER_DUMP["active"] and getattr(self, "_dump_idx", -1) == 0
        h_post, h_res, attn_in = self.mhc_handler.pre(s, self, "attn", modality_dispatcher)
        if probe:
            _dump_layer("L00_attn_in", attn_in.reshape(attn_in.shape[0], -1), modality_dispatcher)
        with section("attn"):
            attn_out = self.attention(attn_in, rope, varlen_handler, modality_dispatcher)
        if probe:
            _dump_layer("L00_attn_out", attn_out.reshape(attn_out.shape[0], -1), modality_dispatcher)
        s = self.mhc_handler.apply_hpost_and_hres(res=s, out=attn_out, h_post=h_post, h_res=h_res)
        # Eager (MUSA) would otherwise hold both through the MLP.
        del attn_in, attn_out

        h_post, h_res, mlp_in = self.mhc_handler.pre(s, self, "mlp", modality_dispatcher)
        if probe:
            _dump_layer("L00_mlp_in", mlp_in.reshape(mlp_in.shape[0], -1), modality_dispatcher)
        with section("mlp"):
            mlp_out = self.mlp(mlp_in, modality_dispatcher)
        if probe:
            _dump_layer("L00_mlp_out", mlp_out.reshape(mlp_out.shape[0], -1), modality_dispatcher)
        s = self.mhc_handler.apply_hpost_and_hres(res=s, out=mlp_out, h_post=h_post, h_res=h_res)
        return s.reshape(s.shape[0], -1)


# MAGI2_FSDP_PREFETCH=1: issue the next layer's SimpleFSDP all-gathers before running the current layer.
_FSDP_PREFETCH = os.environ.get("MAGI2_FSDP_PREFETCH", "0") == "1"
# MAGI2_FSDP_COALESCE=1: each layer's sharded weights arrive in one all-gather before the layer runs (see builder).
_FSDP_COALESCE = os.environ.get("MAGI2_FSDP_COALESCE", "0") == "1"
# MAGI2_FSDP_CACHE_LAYERS=K: keep the first K layers' gathered dense weights through a denoise (see builder).
# MAGI2_FSDP_CACHE_LAYERS=auto: per denoise, the first step measures its activation peak and the second keeps as many
# leading layers as the free memory holds beyond that peak and MAGI2_FSDP_CACHE_MARGIN_GB (the minimum over ranks).
_FSDP_CACHE_SETTING = os.environ.get("MAGI2_FSDP_CACHE_LAYERS", "0") or "0"
_FSDP_CACHE_AUTO = _FSDP_CACHE_SETTING == "auto"
_FSDP_CACHE_LAYERS = 0 if _FSDP_CACHE_AUTO else int(_FSDP_CACHE_SETTING)
_FSDP_CACHE_MARGIN = float(os.environ.get("MAGI2_FSDP_CACHE_MARGIN_GB", "3")) * 2**30


# MAGI2_DUMP_LAYERS=<dir> (diagnostic): at the first step of a 16-step base denoise (base.py switches it on), rank 0
# saves every layer's output as a fingerprint in sequence order: each row projected on 64 fixed random directions
# plus its norm, gathered over the cp ranks; and the rows' modality. Compares parallel layouts layer by layer.
_DUMP_LAYERS_DIR = os.environ.get("MAGI2_DUMP_LAYERS", "")
LAYER_DUMP = {"active": False}
_DUMP_PROJ: dict = {}


def _dump_rows(tag: str, rows: torch.Tensor) -> None:
    rows = rows.contiguous()
    full = rows
    if dist.is_initialized() and psm.get_world_size("cp") > 1:
        # Every cp rank holds the same number of rows (check_even_ulysses_split), in rank order.
        group = psm.get_parallel_group("cp")
        full = rows.new_empty(rows.shape[0] * dist.get_world_size(group), *rows.shape[1:])
        dist.all_gather_into_tensor(full, rows, group=group)
    if not dist.is_initialized() or dist.get_rank() == 0:
        os.makedirs(_DUMP_LAYERS_DIR, exist_ok=True)
        torch.save(full.cpu(), os.path.join(_DUMP_LAYERS_DIR, f"{tag}.pt"))


def _dump_layer(tag: str, hidden: torch.Tensor, modality_dispatcher: ModalityDispatcher) -> None:
    h = ModalityDispatcher.inv_permute(hidden, modality_dispatcher.inv_permute_mapping).float()
    proj = _DUMP_PROJ.get(h.shape[1])
    if proj is None:
        g = torch.Generator().manual_seed(0)
        proj = _DUMP_PROJ[h.shape[1]] = (torch.randn(h.shape[1], 64, generator=g) / h.shape[1] ** 0.5).to(h.device)
    _dump_rows(tag, torch.cat([h @ proj, h.norm(dim=1, keepdim=True)], dim=1))


class TransformerBlock(nn.Module):
    """The layer stack."""

    layer_cls = TransFormerLayer

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        self.layers = nn.ModuleList([self.layer_cls(model_config, i) for i in range(model_config.num_layers)])
        for i, layer in enumerate(self.layers):
            layer._dump_idx = i
        self._kept = False
        # MAGI2_FSDP_CACHE_LAYERS=auto: the denoise this stack last saw, its phase and its first step's start.
        self._cache_epoch, self._cache_phase, self._cache_base = -1, "", 0
        self._layer_bytes: Optional[list[int]] = None

    def _auto_cache(self) -> None:
        """MAGI2_FSDP_CACHE_LAYERS=auto, before each forward: measure the denoise's first step, size the cache on its
        second. Every rank keeps the same layers, as the all-gathers they skip are collectives."""
        from lightx2v.models.networks.magi2_s5000.distributed.simple_fsdp import builder

        if self._layer_bytes is None:
            self._layer_bytes = [builder.gathered_bytes(layer) for layer in self.layers]
        if not any(self._layer_bytes):
            return
        epoch = builder.denoise_epoch()
        if epoch != self._cache_epoch:
            self._cache_epoch, self._cache_phase = epoch, "measure"
            builder.unkeep_all()
            PLATFORM.synchronize()
            PLATFORM.reset_peak_memory_stats()
            self._cache_base = PLATFORM.memory_allocated()
            return
        if self._cache_phase != "measure":
            return
        self._cache_phase = "kept"
        peak = PLATFORM.max_memory_allocated() - self._cache_base
        free, _total = PLATFORM.mem_get_info()
        budget = free + PLATFORM.memory_reserved() - PLATFORM.memory_allocated() - peak - _FSDP_CACHE_MARGIN
        count, used = 0, 0
        while count < len(self.layers) and used + self._layer_bytes[count] <= budget:
            used += self._layer_bytes[count]
            count += 1
        if dist.is_initialized():
            agreed = torch.tensor([count], device=PLATFORM.device())
            dist.all_reduce(agreed, op=dist.ReduceOp.MIN)
            count = int(agreed.item())
        for layer in self.layers[:count]:
            builder.keep_gathered(layer)
        if not dist.is_initialized() or dist.get_rank() == 0:
            print(
                f"[fsdp cache] auto: first-step activation peak {peak / 2**30:.1f} GiB, budget {budget / 2**30:.1f} GiB "
                f"-> keeping {count} layer(s), {sum(self._layer_bytes[:count]) / 2**30:.1f} GiB",
                flush=True,
            )

    def forward(
        self, x: torch.Tensor, rope: torch.Tensor, varlen_handler: VarlenHandler, modality_dispatcher: ModalityDispatcher
    ) -> torch.Tensor:
        """``x`` comes in and goes out in ``modality_dispatcher``'s permuted (modality-grouped) row order. The caller
        permutes it, so the one copy it holds through the call is the one the first layer reads."""
        x = x.to(torch.bfloat16)
        if _FSDP_CACHE_AUTO:
            self._auto_cache()
        if _FSDP_CACHE_LAYERS and not self._kept:
            from lightx2v.models.networks.magi2_s5000.distributed.simple_fsdp.builder import keep_gathered

            kept = sum(keep_gathered(layer) for layer in self.layers[:_FSDP_CACHE_LAYERS])
            self._kept = True
            if not dist.is_initialized() or dist.get_rank() == 0:
                print(f"[fsdp cache] keeping the gathered weights of {kept} sharded parameter(s) in {_FSDP_CACHE_LAYERS} layer(s)", flush=True)
        dumping = bool(_DUMP_LAYERS_DIR) and LAYER_DUMP["active"]
        if dumping:
            modality = ModalityDispatcher.inv_permute(modality_dispatcher.permuted_modality_mapping, modality_dispatcher.inv_permute_mapping)
            _dump_rows("modality", modality.to(torch.int32).unsqueeze(1))
            _dump_layer("input", x, modality_dispatcher)
        if _FSDP_COALESCE:
            # Imported here: the eager path without SimpleFSDP never imports torchtitan.
            from lightx2v.models.networks.magi2_s5000.distributed.simple_fsdp.builder import drop_ready, gather_coalesced

            for i, layer in enumerate(self.layers):
                gather_coalesced(layer)
                x = layer(x, rope, varlen_handler, modality_dispatcher)
                drop_ready()
                if dumping:
                    _dump_layer(f"layer{i:02d}", x, modality_dispatcher)
            return x
        if not _FSDP_PREFETCH:
            for i, layer in enumerate(self.layers):
                x = layer(x, rope, varlen_handler, modality_dispatcher)
                if dumping:
                    _dump_layer(f"layer{i:02d}", x, modality_dispatcher)
            return x
        # Imported here: the eager path without SimpleFSDP never imports torchtitan.
        from lightx2v.models.networks.magi2_s5000.distributed.simple_fsdp.builder import drop_prefetched, prefetch_gathers

        drop_prefetched()
        prefetch_gathers(self.layers[0])
        for i, layer in enumerate(self.layers):
            if i + 1 < len(self.layers):
                prefetch_gathers(self.layers[i + 1])
            x = layer(x, rope, varlen_handler, modality_dispatcher)
            if dumping:
                _dump_layer(f"layer{i:02d}", x, modality_dispatcher)
        drop_prefetched()
        return x


def _validate_inference_model_config(model_config: ModelConfig) -> None:
    if not model_config.mhc_config.enable:
        raise ValueError("Magi2 inference expects mhc_config.enable=true.")
    if not model_config.attn_gating.enable:
        raise ValueError("Magi2 inference expects scalar attention gating to be enabled.")
    if not model_config.attn_sinks.enable:
        raise ValueError("Magi2 inference expects sh-layout attention sinks.")
    if model_config.tile_indexer_config is None:
        from lightx2v.models.networks.magi2_s5000.model.magi2.dev_bf16 import dev_bf16_enabled

        if not dev_bf16_enabled():
            raise ValueError("Magi2 inference runs window_dsa attention: set arch_config.tile_indexer_config.")


class TokenLayout(NamedTuple):
    """Where each modality sits in this cp rank's rows: ``modality`` counts the time tokens as text, as the layers
    read them; ``time_idx`` keeps them apart for the pre_adapter."""

    modality: torch.Tensor
    video_idx: torch.Tensor
    audio_idx: torch.Tensor
    text_idx: torch.Tensor
    time_idx: torch.Tensor
    # Rows per modality (video, audio, text) on the CP-8 rank holding this rank's rows: the mHC K split.
    split_rows: Optional[list[int]] = None

    @classmethod
    def of(cls, modality_mapping: torch.Tensor, split_rows: Optional[list[int]] = None) -> "TokenLayout":
        time_mask = modality_mapping == Modality.TIME
        modality = modality_mapping.clone()
        modality[time_mask] = Modality.TEXT
        rows = ((modality == m).nonzero().flatten() for m in (Modality.VIDEO, Modality.AUDIO, Modality.TEXT))
        return cls(modality, *rows, time_mask.nonzero().flatten(), split_rows)

    @property
    def rows(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The pre_adapter's row arguments."""
        return self.video_idx, self.audio_idx, self.text_idx, self.time_idx


def mhc_split_rows(modality_mapping: torch.Tensor) -> Optional[list[int]]:
    """Rows per modality of the CP-8 rank (``split_ref_cp``) whose rows this cp rank holds, from the whole
    sequence's ``modality_mapping``; None when the cp is not larger, or its ranks do not nest in the CP-8 ranks.
    One forward counts them once, before the layers."""
    ref = split_ref_cp()
    group = psm.get_parallel_group("cp")
    cp = 1 if group is None else dist.get_world_size(group)
    if not ref or cp <= ref:
        return None
    total, rank = modality_mapping.shape[0], dist.get_rank(group)
    if total % cp:
        return None
    start = total // ref * (rank * ref // cp)
    window = modality_mapping[start : start + total // ref]
    window = window.masked_fill(window == Modality.TIME, int(Modality.TEXT))
    counts = torch.stack([(window == m).sum() for m in (Modality.VIDEO, Modality.AUDIO, Modality.TEXT)])
    return [int(c) for c in counts.tolist()]


class Transformer(nn.Module):
    pre_adapter_cls = PreAdapter

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__()
        _validate_inference_model_config(model_config)
        self.config = model_config
        adapter_config = AdapterConfig(
            hidden_size=model_config.hidden_size,
            num_attention_heads=model_config.num_heads_q,
            text_in_channels=model_config.text_in_channels,
            video_in_channels=model_config.video_in_channels,
            audio_in_channels=model_config.audio_in_channels,
            virtual_width_factor=model_config.mhc_config.num_stream,
            use_multimodal_rope=model_config.use_multimodal_rope,
        )
        self.pre_adapter = self.pre_adapter_cls(adapter_config)
        self.post_adapter = PostAdapter(adapter_config)
        self.block = TransformerBlock(model_config)
        self._window_dsa = model_config.tile_indexer_config is not None
        if self._window_dsa:
            for index, layer in enumerate(self.block.layers):
                layer.attention._indexer_key = index

    def forward(
        self,
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        modality_mapping: torch.Tensor,
        varlen_handler: VarlenHandler,
        time_token_sequence: Optional[torch.Tensor] = None,
        x_dispatched: bool = False,
        *,
        window_dsa_key: Optional[PackedWindowDSAKey] = None,
    ) -> torch.Tensor:
        # x_dispatched: ``x`` already holds only this cp rank's rows (``Magi2DataProxy.process_input(cp_shard=...)``),
        # built for this call: its storage is freed once embedded, though the caller still holds the tensor.
        with self.window_dsa_scope(window_dsa_key):
            x, coords_mapping, layout, time_token_sequence = self.shard_inputs(
                x, coords_mapping, modality_mapping, time_token_sequence, x_dispatched
            )
            x, rope = self.run_pre_adapter(x, coords_mapping, layout, time_token_sequence, free_input=x_dispatched)
            return self.run_post_adapter(self.run_block(x, rope, layout, varlen_handler), layout)

    @contextlib.contextmanager
    def window_dsa_scope(self, key: Optional[PackedWindowDSAKey]) -> Iterator[None]:
        """The request's window_dsa plan (from the data proxy, in its dispatch order) around the layers of one
        forward. None opens no scope: a dense model, or a caller already inside one."""
        if key is None:
            yield
            return
        if not self._window_dsa:
            raise ValueError("a window_dsa plan was passed to a dense magi2 model (arch_config.tile_indexer_config unset)")
        tile_indexers = {layer.attention._indexer_key: layer.attention.tile_indexer for layer in self.block.layers}
        with _window_dsa_scope(key, tile_indexers):
            yield

    @staticmethod
    def shard_inputs(
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        modality_mapping: torch.Tensor,
        time_token_sequence: Optional[torch.Tensor] = None,
        x_dispatched: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, TokenLayout, Optional[torch.Tensor]]:
        """This cp rank's rows of the inputs, and their layout."""
        if not x_dispatched:
            x = ulysses_scheduler().dispatch(x)
        split_rows = mhc_split_rows(modality_mapping)
        coords_mapping = ulysses_scheduler().dispatch(coords_mapping)
        modality_mapping = ulysses_scheduler().dispatch(modality_mapping)
        if time_token_sequence is not None:
            time_token_sequence = ulysses_scheduler().dispatch(time_token_sequence)
        check_even_ulysses_split()
        return x, coords_mapping, TokenLayout.of(modality_mapping, split_rows), time_token_sequence

    def run_pre_adapter(
        self,
        x: torch.Tensor,
        coords_mapping: torch.Tensor,
        layout: TokenLayout,
        time_token_sequence: Optional[torch.Tensor] = None,
        *,
        free_input: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The input rows embedded: the hidden and its rope. ``free_input`` frees ``x``'s storage once embedded."""
        hidden, rope = self.pre_adapter(x, coords_mapping, *layout.rows, dtype=torch.bfloat16)
        if free_input:
            # fp32 and padded to the text width: 4.8 GiB per rank for a 30 s SR, alive in the caller through the layers.
            x.untyped_storage().resize_(0)
        if time_token_sequence is not None and time_token_sequence.shape[-1] > 0:
            hidden[:, : time_token_sequence.shape[-1]] = time_token_sequence.to(hidden.dtype)
        return hidden, rope

    def run_block(
        self, hidden: torch.Tensor, rope: torch.Tensor, layout: TokenLayout, varlen_handler: VarlenHandler
    ) -> torch.Tensor:
        """This model's layers on the hidden, in and out in the input's row order. Frees ``hidden``'s storage once
        permuted: the caller hands its rows over."""
        modality_dispatcher = ModalityDispatcher(layout.modality, 3)
        modality_dispatcher.split_rows = layout.split_rows
        inv_permute_mapping = modality_dispatcher.inv_permute_mapping
        permuted = modality_dispatcher._permute(hidden)
        # The callers hold the unpermuted rows through every layer: 6.1 GiB per rank for a 30 s SR.
        hidden.untyped_storage().resize_(0)
        hidden = self.block(permuted, rope, varlen_handler=varlen_handler, modality_dispatcher=modality_dispatcher)
        # The compiled block keeps its first call's inputs alive: unfreed, a 30 s SR rank carries those 5.5 GiB of rows
        # through every later step.
        if hidden.untyped_storage().data_ptr() != permuted.untyped_storage().data_ptr():
            permuted.untyped_storage().resize_(0)
        return ModalityDispatcher.inv_permute(hidden, inv_permute_mapping)

    def run_post_adapter(self, hidden: torch.Tensor, layout: TokenLayout) -> torch.Tensor:
        """The output of every row, gathered from the cp ranks."""
        return ulysses_scheduler().undispatch(self.post_adapter(hidden, layout.video_idx, layout.audio_idx))
