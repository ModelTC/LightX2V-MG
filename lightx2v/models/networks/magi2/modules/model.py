"""MAGI-2 multimodal transformer with shared sequence and expert parallelism."""

import torch
import torch.distributed as dist
from torch import nn

from ..arch_config import Magi2ArchConfig
from ..checkpoint_io import Magi2ExpertShard
from ..packing import gather_packed_rows, register_process_group
from .base_model import Magi2DiTBase
from .kernels import expert_sum, magi2_fa3_sink_attn_qkv_op, routed_experts, sink_attention
from .layers import GroupedLinear, HyperConnection, RMSNorm, swiglu7, unscaled_rms
from .loader import load_magi2_weights


def _rotate(x, rope):
    sin, cos = rope[:, None].float().chunk(2, dim=-1)
    half = sin.size(-1)
    a, b, tail = x.split((half, half, x.size(-1) - 2 * half), dim=-1)
    return torch.cat((a * cos - b * sin, b * cos + a * sin, tail), dim=-1).bfloat16()


class Attention(nn.Module):
    def __init__(self, arch, num_modality, sp_group, backend):
        super().__init__()
        hidden, dim = arch.hidden_size, arch.head_dim
        heads, kv_heads = arch.num_attention_heads, arch.num_query_groups
        self.qkv_sizes = (heads * dim, kv_heads * dim, kv_heads * dim)
        self.dim = dim
        self.heads = heads
        self.kv_heads = kv_heads
        self.backend = backend
        self.group_key = register_process_group(sp_group)
        size = dist.get_world_size(sp_group) if sp_group is not None else 1
        rank = dist.get_rank(sp_group) if sp_group is not None else 0
        self.local_heads = heads // size
        self.head_start = rank * self.local_heads

        self.pre_norm = RMSNorm(hidden, num_modality)
        self.linear_g = GroupedLinear(hidden, heads, num_modality, dtype=torch.float32)
        self.linear_qkv = GroupedLinear(hidden, sum(self.qkv_sizes), num_modality)
        self.linear_proj = GroupedLinear(heads * dim, hidden, num_modality)
        self.q_norm = RMSNorm(dim, num_modality, out_dtype=torch.float32)
        self.k_norm = RMSNorm(dim, num_modality, out_dtype=torch.float32)
        self.sinks = nn.Parameter(torch.empty(heads, dtype=torch.float32))

    def forward(self, x, rope, ctx):
        x = self.pre_norm(x, ctx.sizes)
        gate = self.linear_g(x.float(), ctx.sizes)
        qkv = self.linear_qkv(x, ctx.sizes)
        sinks = self.sinks.narrow(0, self.head_start, self.local_heads)
        # Projections use modality order. RoPE and padding use sequence order.
        if self.backend == "fused":
            out = magi2_fa3_sink_attn_qkv_op(
                qkv[ctx.inv_perm],
                gate[ctx.inv_perm],
                self.q_norm.weight,
                self.k_norm.weight,
                rope,
                ctx.modality,
                sinks,
                ctx.valid,
                self.q_norm.num_modality,
                self.heads,
                self.kv_heads,
                self.dim,
                self.q_norm.eps,
                self.dim**-0.5,
                self.group_key,
            )
            return self.linear_proj(out[ctx.perm], ctx.sizes)

        q, k, v = qkv.split(self.qkv_sizes, dim=-1)
        q = self.q_norm(q.unflatten(-1, (-1, self.dim)), ctx.sizes)
        k = self.k_norm(k.unflatten(-1, (-1, self.dim)), ctx.sizes)
        q = _rotate(q[ctx.inv_perm], rope)
        k = _rotate(k[ctx.inv_perm], rope)
        v = v.unflatten(-1, (-1, self.dim))[ctx.inv_perm]
        out = sink_attention(q, k, v, sinks, ctx.valid, self.group_key)
        gated = out[ctx.perm].float() * gate.sigmoid().unsqueeze(-1)
        return self.linear_proj(gated.flatten(1).bfloat16(), ctx.sizes)


class MultiHeadMoE(nn.Module):
    def __init__(self, arch, width, sp_group, config):
        super().__init__()
        size = dist.get_world_size(sp_group) if sp_group is not None else 1
        self.group_key = register_process_group(sp_group)
        self.heads = arch.moe_num_heads
        self.top_k = arch.moe_top_k
        self.scale = arch.moe_route_scale
        self.backend = config.get("moe_backend", "torch")
        self.chunk_size = config.get("moe_chunk_size", 0)
        experts = (self.heads // size) * arch.moe_num_experts
        dim, mid = width // self.heads, arch.moe_expert_intermediate_size
        self.router = nn.Linear(dim, experts, bias=False, dtype=torch.float32)
        self.router.register_buffer("expert_bias", torch.zeros(experts, dtype=torch.float32))
        self.W_gate_up = nn.Parameter(torch.empty(experts, 2 * mid, dim, dtype=torch.bfloat16))
        self.W_down = nn.Parameter(torch.empty(experts, dim, mid, dtype=torch.bfloat16))

    def forward(self, x):
        out = routed_experts(
            x.unflatten(-1, (self.heads, -1)), self.router.weight, self.router.expert_bias, self.W_gate_up, self.W_down, self.top_k, self.scale, self.group_key, self.backend, self.chunk_size
        )
        return out.flatten(1)


class MoELayer(nn.Module):
    def __init__(self, arch, sp_group, config):
        super().__init__()
        hidden = arch.hidden_size
        width = arch.split_merge_dim
        shared = arch.moe_shared_expert_intermediate_size
        specific = arch.moe_modality_expert_intermediate_size
        self.pre_norm = RMSNorm(hidden, 3)
        self.fused = config.get("fused_ops", False)
        self.split_linear = GroupedLinear(hidden, width)
        self.merge_linear = GroupedLinear(width, hidden)
        self.moe_mlp = MultiHeadMoE(arch, width, sp_group, config)
        self.shared_gate_up_proj = GroupedLinear(hidden, 2 * shared)
        self.shared_down_proj = GroupedLinear(shared, hidden)
        self.modality_gate_up_proj = GroupedLinear(hidden, 2 * specific, 3)
        self.modality_down_proj = GroupedLinear(specific, hidden, 3)

    def forward(self, x, ctx):
        x = self.pre_norm(x, ctx.sizes)
        routed = self.merge_linear(self.moe_mlp(self.split_linear(x)))
        shared = self.shared_down_proj(swiglu7(self.shared_gate_up_proj(x), self.fused).to(x.dtype))
        specific = swiglu7(self.modality_gate_up_proj(x, ctx.sizes), self.fused).to(x.dtype)
        specific = self.modality_down_proj(specific, ctx.sizes)
        if torch.compiler.is_compiling():
            return expert_sum(routed, shared, specific)
        return routed + (shared + specific)


class DenseMLP(nn.Module):
    def __init__(self, arch, fused):
        super().__init__()
        h, f = arch.hidden_size, arch.dense_intermediate_size
        self.fused = fused
        self.pre_norm = RMSNorm(h, 3)
        self.gate_up_proj = GroupedLinear(h, 2 * f, 3)
        self.down_proj = GroupedLinear(f, h, 3)

    def forward(self, x, ctx):
        h = self.pre_norm(x, ctx.sizes)
        h = swiglu7(self.gate_up_proj(h, ctx.sizes), self.fused).to(x.dtype)
        return self.down_proj(h, ctx.sizes)


class Magi2Block(nn.Module):
    def __init__(self, arch, layer_idx, sp_group, config):
        super().__init__()
        fused = config.get("fused_ops", False)
        dense = layer_idx in arch.mm_layers
        modalities = 3 if dense else 1
        self.streams = arch.num_stream
        self.mhc_attn = HyperConnection(self.streams, arch.hidden_size, modalities, fused)
        self.mhc_mlp = HyperConnection(self.streams, arch.hidden_size, modalities, fused)
        self.attention = Attention(arch, modalities, sp_group, config.get("attention_backend", "auto"))
        self.mlp = DenseMLP(arch, fused) if dense else MoELayer(arch, sp_group, config)

    def forward(self, x, rope, ctx):
        s = x.view(len(x), self.streams, -1)
        post, mix, h = self.mhc_attn.pre(s, ctx)
        s = self.mhc_attn.post(s, self.attention(h, rope, ctx), post, mix)
        post, mix, h = self.mhc_mlp.pre(s, ctx)
        s = self.mhc_mlp.post(s, self.mlp(h, ctx), post, mix)
        return s.flatten(1)


class PreAdapter(nn.Module):
    def __init__(self, arch):
        super().__init__()
        width = arch.residual_stream_dim
        self.video_embedder = nn.Linear(arch.video_in_channels, width, dtype=torch.float32)
        self.audio_embedder = nn.Linear(arch.audio_in_channels, width, dtype=torch.float32)
        self.text_embedder = nn.Linear(arch.text_in_channels, width, dtype=torch.float32)

    def forward(self, x, text, time_features, ctx):
        # Enter modality order once. Attention restores sequence order for RoPE and the SP exchange.
        out = x.new_empty((len(x), self.video_embedder.out_features), dtype=torch.bfloat16)
        video, audio, words = out.split(ctx.sizes)
        video_idx, audio_idx, _ = ctx.perm.split(ctx.sizes)
        video.copy_(self.video_embedder(x[video_idx, : self.video_embedder.in_features].float()))
        audio.copy_(self.audio_embedder(x[audio_idx, : self.audio_embedder.in_features].float()))
        words.copy_(self.text_embedder(text.float()))
        out[:, : time_features.shape[1]] = time_features[ctx.perm].to(out.dtype)
        return out


class PostAdapter(nn.Module):
    def __init__(self, arch):
        super().__init__()
        width = arch.residual_stream_dim
        self.final_linear_video = nn.Linear(width, arch.video_in_channels, bias=False, dtype=torch.float32)
        self.final_linear_audio = nn.Linear(width, arch.audio_in_channels, bias=False, dtype=torch.float32)

    def forward(self, x, ctx):
        video, audio, _ = x.split(ctx.sizes)
        out = x.new_zeros((len(x), self.final_linear_audio.out_features), dtype=torch.float32)
        v_out, a_out, _ = out.split(ctx.sizes)
        v_out[:, : self.final_linear_video.out_features] = self.final_linear_video(unscaled_rms(video))
        a_out.copy_(self.final_linear_audio(unscaled_rms(audio)))
        return out[ctx.inv_perm]


class Magi2Model(Magi2DiTBase):
    def __init__(self, config, device, sp_group):
        super().__init__()
        arch = self.arch_config = Magi2ArchConfig()
        parallel = config.get("parallel") or {}
        shard = Magi2ExpertShard.from_group(ep_group=sp_group, num_heads=arch.moe_num_heads, num_experts=arch.moe_num_experts)
        if arch.num_query_groups % shard.ep_size:
            raise ValueError(f"MAGI-2 SP size {shard.ep_size} must divide {arch.num_query_groups} KV heads")

        with torch.device("meta"):
            self.pre_adapter = PreAdapter(arch)
            self.blocks = nn.ModuleList(Magi2Block(arch, i, sp_group, config) for i in range(arch.num_layers))
            self.post_adapter = PostAdapter(arch)

        offload = config.get("cpu_offload", False)
        by_block = offload and config.get("offload_granularity", "model") == "block"
        adapter_device = torch.device("cpu") if offload and not by_block else device
        pin_weights = offload and config.get("magi2_pin_cpu_weights", config.get("pin_cpu_memory", False))
        resident = frozenset()
        budget = float(config.get("magi2_block_resident_gb", 0)) if by_block else 0
        if budget > 0:
            adapter_bytes = sum(t.nbytes for adapter in (self.pre_adapter, self.post_adapter) for t in adapter.state_dict().values())
            group_size = shard.ep_size if parallel.get("shard_linear") else 1

            def local_bytes(t):
                if t.ndim == 2 and t.dtype == torch.bfloat16:
                    return t.nbytes // group_size
                return t.nbytes

            block_bytes = {i: sum(map(local_bytes, block.state_dict().values())) for i, block in enumerate(self.blocks)}
            resident, _ = self._select_block_offload_residency(budget, adapter_bytes, block_bytes)
            self._log_block_offload_plan(budget, adapter_bytes, block_bytes, resident, pin_cpu_weights=pin_weights)

        self._packed_experts = load_magi2_weights(
            self,
            config["base_ckpt"],
            shard,
            adapter_device,
            offload_blocks=by_block,
            pin_memory=pin_weights,
            pack_experts=config.get("magi2_pack_experts", False),
            preallocate_experts=config.get("magi2_preallocate_experts", False),
            resident_block_indices=resident,
            weight_group=sp_group if parallel.get("shard_linear") else None,
        )
        self.eval().requires_grad_(False)
        self.init_residency(
            config=config,
            arch_config=arch,
            device=device,
            sp_group=sp_group,
            initially_on_cpu=offload,
            adapters_on_device=by_block,
            resident_block_indices=resident,
        )
        self._log_param_summary(f"base (sp=ep={shard.ep_size})", self)

    def _ensure_block_runner(self):
        if self._block_runner is not None:
            return
        super()._ensure_block_runner()
        if self._packed_experts:
            for pool in self._block_runner.pools:
                for index, source in pool.sources.items():
                    source.tensors.update(self._packed_experts.get(index, {}))

    def infer_block(self, block, state, rope, ctx):
        return block(state, rope, ctx)

    @torch.no_grad()
    def forward(self, seq):
        def run():
            hidden = self.pre_adapter(seq.local_static_x, seq.local_text, seq.features, seq.ctx)
            hidden = self._run_blocks(hidden, (seq.rope, seq.ctx))
            return gather_packed_rows(self.post_adapter(hidden, seq.ctx), seq.plan, self.sp_group)

        return self._run_with_residency(run)
