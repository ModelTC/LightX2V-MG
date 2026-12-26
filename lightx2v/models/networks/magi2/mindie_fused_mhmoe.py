# SPDX-License-Identifier: Apache-2.0
"""MindIE-SD ``fused_mhmoe`` adapter for official MAGI-2 multi-head MoE layers (Ascend NPU).

MindIE-SD performs no weight quantization: the caller owns the MAgi-2 mixed
quantization business logic (routed W4A4 MXFP4 clip 7.25 + shared/modality W8A8
MXFP8, both OCP group 32 with E8M0 scales) and hands already packed ``uint8``
tensors plus scales to the 14-argument :func:`mindiesd.fused_mhmoe` entry
through :class:`MHMoEQuantWeight` / :class:`SharedExpertWeights`.  Passing
plain BF16 :class:`MHMoEWeight` / BF16 :class:`SharedExpertWeights` selects the
native BF16 d512 kernel instead.

Three quantization paths are supported by this adapter:

* ``moe_precision="mixed"``  : routed MXFP4 + shared/modality MXFP8;
* ``moe_precision="w8a8"``   : routed + shared/modality all MXFP8 (``mxfp8_e4m3fn`` -> ``local_moe_ffn_w8a8`` d512);
* ``moe_precision="bf16"``   : no quantization, BF16 routed + shared/modality.

The quantizers below are self-contained (ported from the removed MindIE-SD
reference quantizers / vllm-omni ``mhmoe_quant.py``) and match the Ascend 950
device kernels bit-for-bit:

* FP4 E2M1 signed LUT, exact RNE ties-to-even, packed lo=even / hi=odd;
* E4M3FN exact RNE encoder, saturating to +/-448;
* E8M0 scale exponent ``clamp((bits(amax * inv_max) + 0x7FFFFF) >> 23, 1, 253)``.

Official MAGI-2 geometry is rectangular (hidden 6144, 16 heads x head_dim 512
= split/merge dim 8192), so ``MHMoEConfig(hidden_size=6144)`` is passed
explicitly while ``num_heads * head_dim`` stays 8192.
"""

from __future__ import annotations

import struct

import torch

NATIVE_MOE_BACKEND = "native"
MINDIE_FUSED_MOE_BACKEND = "mindie_fused"
MINDIE_FUSED_BF16_MOE_BACKEND = "mindie_fused_bf16"
MINDIE_FUSED_W8A8_MOE_BACKEND = "mindie_fused_w8a8"
MINDIE_MOE_BACKENDS = (
    MINDIE_FUSED_MOE_BACKEND,
    MINDIE_FUSED_BF16_MOE_BACKEND,
    MINDIE_FUSED_W8A8_MOE_BACKEND,
)
VALID_MOE_BACKENDS = (NATIVE_MOE_BACKEND,) + MINDIE_MOE_BACKENDS

MX_GROUP_SIZE = 32
QUANT_PRECISION_MIXED = "mixed"
QUANT_PRECISION_W8A8 = "w8a8"
QUANT_PRECISION_BF16 = "bf16"
VALID_MOE_PRECISIONS = (QUANT_PRECISION_MIXED, QUANT_PRECISION_W8A8, QUANT_PRECISION_BF16)

# Raw official-BF16 target names (relative to ``blocks.N.mlp``) that are replaced
# by packed uint8 (mixed) or transposed/stacked BF16 (bf16) weights under
# ``blocks.N.mlp.mindie``.
MINDIE_RAW_MOE_KEYS = (
    "moe_mlp.experts.w13_weight",
    "moe_mlp.experts.w2",
    "shared_expert_fc1.weight",
    "shared_expert_fc2.weight",
    "modality_specific_shared_expert_fc1.weight",
    "modality_specific_shared_expert_fc2.weight",
)

# Packed quantized weight leaf names under ``blocks.N.mlp.mindie``.
MINDIE_PACKED_LEAF_NAMES = (
    "w_gate_weight",
    "w_gate_weight_scale",
    "w_up_weight",
    "w_up_weight_scale",
    "w_down_weight",
    "w_down_weight_scale",
    "w_shared_fc1",
    "w_shared_fc1_scale",
    "w_shared_fc2",
    "w_shared_fc2_scale",
)

# Unquantized BF16 leaf names under ``blocks.N.mlp.mindie`` (MindIE d512 BF16).
MINDIE_BF16_LEAF_NAMES = (
    "w_gate_weight",
    "w_up_weight",
    "w_down_weight",
    "w_shared_fc1",
    "w_shared_fc2",
)

# MindIE-SD mixed d512 kernel contract for official MAGI-2 (W4A4 routed + W8A8 shared).
_MINDIE_D512_CONTRACT = {
    "moe_head_dim": 512,
    "hidden_size": 6144,
    "moe_num_heads": 16,
    "moe_num_experts": 256,
    "moe_top_k": 8,
    "moe_expert_intermediate_size": 2048,
    "num_modality": 3,
}

# IEEE-754 FP32 constants matching the Ascend 950 kernel bit-for-bit.
_INV_FP4_7_25_F32: float = struct.unpack("<f", struct.pack("<I", 0x3E0D3DCB))[0]
_INV_E4M3_MAX_F32: float = struct.unpack("<f", struct.pack("<I", 0x3B124925))[0]

_MINDIESD = None
_MH_CONFIG_CACHE: dict[tuple, object] = {}
_PARALLEL_CONFIG_CACHE: dict[tuple, object] = {}
_ACTIVE_LOGGED = False


# --------------------------------------------------------------------------
# Local MXFP4 / MXFP8 quantizers (moved up from MindIE-SD into LightX2V)
# --------------------------------------------------------------------------
def _is_valid_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _e8m0_to_f32(e_i32: torch.Tensor) -> torch.Tensor:
    """Decode OCP MX E8M0 biased exponents (0..255) to exact IEEE-754 FP32."""
    e = e_i32.to(torch.int32)
    bits = torch.bitwise_left_shift(e, 23)
    zero_bits = torch.tensor(0x00400000, dtype=torch.int32, device=e.device)
    nan_bits = torch.tensor(0x7FC00000, dtype=torch.int32, device=e.device)
    bits = torch.where(e == 0, zero_bits, bits)
    bits = torch.where(e == 0xFF, nan_bits, bits)
    return bits.view(torch.float32)


def _compute_e8m0_ceil(amax_f32: torch.Tensor, inv_max_f32: float) -> torch.Tensor:
    """Compute exact IEEE-754 clamp((bits(amax * inv_max) + 0x7FFFFF) >> 23, 1, 253)."""
    inv_t = torch.tensor(inv_max_f32, dtype=torch.float32, device=amax_f32.device)
    scaled = (amax_f32.to(torch.float32) * inv_t).contiguous()
    bits = scaled.view(torch.int32) & 0x7FFFFFFF
    return torch.clamp(torch.bitwise_right_shift(bits + 0x007FFFFF, 23), 1, 253)


def _quantize_fp4_e2m1_codes_rne_i32(x_f32: torch.Tensor) -> torch.Tensor:
    """Round FP32 values to 4-bit OCP FP4 E2M1 codes (0..15) using exact RNE ties-to-even."""
    x_c = x_f32.contiguous()
    sign = (x_c.view(torch.int32) < 0).to(torch.int32) << 3
    ax = x_c.abs()
    mag = (
        (ax > 0.25).to(torch.int32)
        + (ax >= 0.75).to(torch.int32)
        + (ax > 1.25).to(torch.int32)
        + (ax >= 1.75).to(torch.int32)
        + (ax > 2.50).to(torch.int32)
        + (ax >= 3.50).to(torch.int32)
        + (ax > 5.00).to(torch.int32)
    )
    return mag | sign


def _pack_fp4_e2m1(x_f32: torch.Tensor) -> torch.Tensor:
    """Quantize FP32 [..., K] (even K) -> packed uint8 [..., K // 2] (lo=even, hi=odd)."""
    if x_f32.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even for FP4 packing, got {tuple(x_f32.shape)}")
    codes = _quantize_fp4_e2m1_codes_rne_i32(x_f32)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed.to(torch.uint8).contiguous()


def _encode_f32_to_e4m3fn_u8(val_f32: torch.Tensor) -> torch.Tensor:
    """Encode FP32 to OCP FP8 E4M3FN uint8 using exact RNE (saturates to +/-448)."""
    x = val_f32.to(torch.float32).contiguous()
    sign = (x.view(torch.int32) < 0).to(torch.int32) << 7
    ax = x.abs().clamp(max=448.0).contiguous()
    ax_i32 = ax.view(torch.int32)

    e32 = torch.bitwise_right_shift(ax_i32, 23) & 0xFF
    m32 = ax_i32 & 0x7FFFFF
    m3 = torch.bitwise_right_shift(m32, 20)
    rem = m32 & 0xFFFFF
    inc = ((rem > 0x80000) | ((rem == 0x80000) & ((m3 & 1) == 1))).to(torch.int32)
    code_norm = (torch.bitwise_left_shift(e32 - 120, 3) | m3) + inc
    code_sub = torch.round(ax * 512.0).to(torch.int32)

    mag = torch.where(ax_i32 < 0x3C800000, code_sub, code_norm)
    return (sign | mag).to(torch.uint8).contiguous()


def quantize_mxfp4_tensor(
    w: torch.Tensor,
    *,
    chunk_rows: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP32 [..., K] (K % 32 == 0) -> MXFP4 clip725 (q_u8, s_u8)."""
    if not _is_valid_int(chunk_rows) or chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be a positive int, got {chunk_rows!r}")
    if w.shape[-1] % MX_GROUP_SIZE != 0:
        raise ValueError(f"Last dim K must be a multiple of {MX_GROUP_SIZE}, got {tuple(w.shape)}")

    lead = w.shape[:-1]
    k = int(w.shape[-1])
    n_groups = k // MX_GROUP_SIZE
    flat_w = w.detach().reshape(-1, k)
    total_rows = int(flat_w.shape[0])
    dev = w.device

    q_out = torch.empty((total_rows, k // 2), dtype=torch.uint8, device=dev)
    s_out = torch.empty((total_rows, n_groups), dtype=torch.uint8, device=dev)
    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        g = flat_w[r0:r1].to(torch.float32).contiguous().reshape(r1 - r0, n_groups, MX_GROUP_SIZE)
        amax = g.abs().amax(dim=-1)
        e_best = _compute_e8m0_ceil(amax, _INV_FP4_7_25_F32)
        inv_scale = _e8m0_to_f32(254 - e_best).unsqueeze(-1)
        q_out[r0:r1] = _pack_fp4_e2m1((g * inv_scale).reshape(r1 - r0, k))
        s_out[r0:r1] = e_best.to(torch.uint8)

    return q_out.reshape(*lead, k // 2).contiguous(), s_out.reshape(*lead, n_groups).contiguous()


def quantize_mxfp8_tensor(
    w: torch.Tensor,
    *,
    chunk_rows: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP32 [..., K] (K % 32 == 0) -> OCP MXFP8 E4M3FN (q_u8, s_u8)."""
    if not _is_valid_int(chunk_rows) or chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be a positive int, got {chunk_rows!r}")
    if w.shape[-1] % MX_GROUP_SIZE != 0:
        raise ValueError(f"Last dim K must be a multiple of {MX_GROUP_SIZE}, got {tuple(w.shape)}")

    lead = w.shape[:-1]
    k = int(w.shape[-1])
    n_groups = k // MX_GROUP_SIZE
    flat_w = w.detach().reshape(-1, k)
    total_rows = int(flat_w.shape[0])
    dev = w.device

    q_out = torch.empty((total_rows, k), dtype=torch.uint8, device=dev)
    s_out = torch.empty((total_rows, n_groups), dtype=torch.uint8, device=dev)
    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        g = flat_w[r0:r1].to(torch.float32).contiguous().reshape(r1 - r0, n_groups, MX_GROUP_SIZE)
        amax = g.abs().amax(dim=-1)
        e_code = _compute_e8m0_ceil(amax, _INV_E4M3_MAX_F32)
        inv_scale = _e8m0_to_f32(254 - e_code).unsqueeze(-1)
        q_out[r0:r1] = _encode_f32_to_e4m3fn_u8((g * inv_scale).reshape(r1 - r0, k))
        s_out[r0:r1] = e_code.to(torch.uint8)

    return q_out.reshape(*lead, k).contiguous(), s_out.reshape(*lead, n_groups).contiguous()


# --------------------------------------------------------------------------
# MindIE-SD entry / config helpers
# --------------------------------------------------------------------------
def _load_mindiesd():
    """Import MindIE-SD lazily; the native path never pays for it."""
    global _MINDIESD
    if _MINDIESD is not None:
        return _MINDIESD
    try:
        import mindiesd
    except ImportError as exc:  # pragma: no cover - depends on runtime image
        raise ImportError("magi2_moe_backend='mindie_fused*' requires MindIE-SD (with the fused_mhmoe entry) on PYTHONPATH; install MindIE-SD or use magi2_moe_backend='native'") from exc
    if not callable(getattr(mindiesd, "fused_mhmoe", None)):
        raise ImportError("Installed MindIE-SD does not export fused_mhmoe; build the branch that provides mindiesd.layers.fused_mhmoe and rebuild its PTA plugin")
    for attr in (
        "MHMoEConfig",
        "MHMoEParallelConfig",
        "MHMoEWeight",
        "MHMoEQuantWeight",
        "SharedExpertWeights",
    ):
        if not hasattr(mindiesd, attr):
            raise ImportError(f"Installed MindIE-SD does not export {attr}; rebuild the module with the official-MAGI-2 API")
    _MINDIESD = mindiesd
    return mindiesd


def validate_mindie_official_arch(arch) -> None:
    """Validate that ``arch`` matches the MindIE-SD d512 kernel contract."""
    actual = {
        "moe_head_dim": arch.split_merge_dim // arch.moe_num_heads if arch.moe_num_heads else -1,
        "hidden_size": arch.hidden_size,
        "moe_num_heads": arch.moe_num_heads,
        "moe_num_experts": arch.moe_num_experts,
        "moe_top_k": arch.moe_top_k,
        "moe_expert_intermediate_size": arch.moe_expert_intermediate_size,
        "num_modality": arch.num_modality,
    }
    mismatched = [f"{key}: expected {expected}, got {actual[key]}" for key, expected in _MINDIE_D512_CONTRACT.items() if actual[key] != expected]
    if mismatched:
        raise ValueError("magi2_moe_backend='mindie_fused*' requires the MindIE-SD d512 kernel geometry:\n  " + "\n  ".join(mismatched))
    if arch.moe_route_norm is not True or arch.moe_score_func != "sigmoid":
        raise ValueError(f"magi2_moe_backend='mindie_fused*' requires moe_route_norm=True and moe_score_func='sigmoid', got route_norm={arch.moe_route_norm!r}, score_func={arch.moe_score_func!r}")


def _pop_and_validate_raw_moe(
    raw: dict[str, torch.Tensor],
    *,
    prefix: str,
    hidden_size: int,
    moe_head_dim: int,
    intermediate_size: int,
    num_modality: int,
    routed_rows: int | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    def _pop(rel: str) -> torch.Tensor:
        key = f"{prefix}.{rel}"
        if key not in raw:
            raise KeyError(f"missing raw MoE tensor {key}")
        return raw.pop(key)

    w13 = _pop("moe_mlp.experts.w13_weight")
    w2 = _pop("moe_mlp.experts.w2")
    shared1 = _pop("shared_expert_fc1.weight")
    shared2 = _pop("shared_expert_fc2.weight")
    mod1 = _pop("modality_specific_shared_expert_fc1.weight")
    mod2 = _pop("modality_specific_shared_expert_fc2.weight")

    for name, tensor in (
        ("w13", w13),
        ("w2", w2),
        ("shared1", shared1),
        ("shared2", shared2),
        ("mod1", mod1),
        ("mod2", mod2),
    ):
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"raw MoE tensor {name} must be torch.bfloat16, got {tensor.dtype}")

    rows = routed_rows if routed_rows is not None else int(w13.shape[0])
    if tuple(w13.shape) != (rows, 2 * intermediate_size, moe_head_dim):
        raise ValueError(f"W_gate_up shape must be {(rows, 2 * intermediate_size, moe_head_dim)} ([rows, 2*I, D] stacked gate/up), got {tuple(w13.shape)}")
    if tuple(w2.shape) != (rows, moe_head_dim, intermediate_size):
        raise ValueError(f"W_down shape must be {(rows, moe_head_dim, intermediate_size)} ([rows, D, I]), got {tuple(w2.shape)}")
    if tuple(shared1.shape) != (2 * intermediate_size, hidden_size):
        raise ValueError(f"shared_gate_up shape must be {(2 * intermediate_size, hidden_size)}, got {tuple(shared1.shape)}")
    if tuple(shared2.shape) != (hidden_size, intermediate_size):
        raise ValueError(f"shared_down shape must be {(hidden_size, intermediate_size)}, got {tuple(shared2.shape)}")
    if tuple(mod1.shape) != (num_modality * 2 * intermediate_size, hidden_size):
        raise ValueError(f"modality_gate_up shape must be {(num_modality * 2 * intermediate_size, hidden_size)}, got {tuple(mod1.shape)}")
    if tuple(mod2.shape) != (num_modality * hidden_size, intermediate_size):
        raise ValueError(f"modality_down shape must be {(num_modality * hidden_size, intermediate_size)}, got {tuple(mod2.shape)}")
    return w13, w2, shared1, shared2, mod1, mod2


def quantize_mindie_moe_unit(
    raw: dict[str, torch.Tensor],
    *,
    prefix: str,
    hidden_size: int,
    moe_head_dim: int,
    intermediate_size: int,
    num_modality: int,
    routed_rows: int | None = None,
) -> dict[str, torch.Tensor]:
    """Pop the raw official BF16 MoE tensors of one block from ``raw`` and return packed uint8 tensors.

    Layout contract of the raw official checkpoint:

    * ``W_gate_up [rows, 2*I, D]``: stacked ``[gate; up]`` per routed expert row;
    * ``W_down [rows, D, I]``: ``[out, in]``;
    * ``shared_gate_up_proj [2*I, hidden]``: stacked ``[gate; up]``;
    * ``modality_gate_up_proj [num_modality*2*I, hidden]``: modality-major stacked
      ``[gate; up]`` blocks in modality order (video, audio, text).
    """
    w13, w2, shared1, shared2, mod1, mod2 = _pop_and_validate_raw_moe(
        raw,
        prefix=prefix,
        hidden_size=hidden_size,
        moe_head_dim=moe_head_dim,
        intermediate_size=intermediate_size,
        num_modality=num_modality,
        routed_rows=routed_rows,
    )
    out: dict[str, torch.Tensor] = {}
    packed_prefix = f"{prefix}.mindie"

    # Routed experts: MXFP4 along the head_dim (gate/up) / intermediate (down) inner axis.
    gate = w13[:, :intermediate_size, :].contiguous()
    up = w13[:, intermediate_size:, :].contiguous()
    for name, tensor in (("w_gate", gate), ("w_up", up)):
        q, s = quantize_mxfp4_tensor(tensor)
        out[f"{packed_prefix}.{name}_weight"] = q
        out[f"{packed_prefix}.{name}_weight_scale"] = s
    q, s = quantize_mxfp4_tensor(w2.contiguous())
    out[f"{packed_prefix}.w_down_weight"] = q
    out[f"{packed_prefix}.w_down_weight_scale"] = s

    # Shared + modality experts: MXFP8 stacked [gate; up], expert 0 = shared, 1.. = modalities.
    fc1 = torch.cat([shared1.unsqueeze(0), mod1.view(num_modality, 2 * intermediate_size, hidden_size)], dim=0).contiguous()
    fc2 = torch.cat([shared2.unsqueeze(0), mod2.view(num_modality, hidden_size, intermediate_size)], dim=0).contiguous()
    q1, s1 = quantize_mxfp8_tensor(fc1)
    q2, s2 = quantize_mxfp8_tensor(fc2)
    out[f"{packed_prefix}.w_shared_fc1"] = q1
    out[f"{packed_prefix}.w_shared_fc1_scale"] = s1
    out[f"{packed_prefix}.w_shared_fc2"] = q2
    out[f"{packed_prefix}.w_shared_fc2_scale"] = s2
    return out


def quantize_mindie_w8a8_moe_unit(
    raw: dict[str, torch.Tensor],
    *,
    prefix: str,
    hidden_size: int,
    moe_head_dim: int,
    intermediate_size: int,
    num_modality: int,
    routed_rows: int | None = None,
) -> dict[str, torch.Tensor]:
    """Pop the raw official BF16 MoE tensors and return all-W8A8 (MXFP8) packed tensors.

    Every routed gate/up/down and shared/modality expert is quantized with OCP
    MXFP8 E4M3FN (group 32, E8M0 scales) and handed to MindIE-SD
    ``fused_mhmoe`` as ``MHMoEQuantWeight(packing="mxfp8_e4m3fn")``; MindIE
    dispatches the ``local_moe_ffn_w8a8`` (d512) kernel.  Leaf names match
    :func:`quantize_mindie_moe_unit` so the same packed weight container is
    reused.  Shapes follow the W8A8 kernel contract (full-width K, not packed):

    * routed gate/up ``[rows, I, D]`` + scale ``[rows, I, D // 32]``;
    * routed down ``[rows, D, I]`` + scale ``[rows, D, I // 32]``;
    * shared/modality fc1 ``[1+N, 2I, hidden]`` + scale ``[1+N, 2I, hidden // 32]``;
    * shared/modality fc2 ``[1+N, hidden, I]`` + scale ``[1+N, hidden, I // 32]``.
    """
    w13, w2, shared1, shared2, mod1, mod2 = _pop_and_validate_raw_moe(
        raw,
        prefix=prefix,
        hidden_size=hidden_size,
        moe_head_dim=moe_head_dim,
        intermediate_size=intermediate_size,
        num_modality=num_modality,
        routed_rows=routed_rows,
    )
    out: dict[str, torch.Tensor] = {}
    packed_prefix = f"{prefix}.mindie"

    # Routed experts: MXFP8 along the head_dim (gate/up) / intermediate (down) inner axis.
    gate = w13[:, :intermediate_size, :].contiguous()
    up = w13[:, intermediate_size:, :].contiguous()
    for name, tensor in (("w_gate", gate), ("w_up", up), ("w_down", w2.contiguous())):
        q, s = quantize_mxfp8_tensor(tensor)
        out[f"{packed_prefix}.{name}_weight"] = q
        out[f"{packed_prefix}.{name}_weight_scale"] = s

    # Shared + modality experts: MXFP8 stacked [gate; up], expert 0 = shared, 1.. = modalities.
    fc1 = torch.cat([shared1.unsqueeze(0), mod1.view(num_modality, 2 * intermediate_size, hidden_size)], dim=0).contiguous()
    fc2 = torch.cat([shared2.unsqueeze(0), mod2.view(num_modality, hidden_size, intermediate_size)], dim=0).contiguous()
    q1, s1 = quantize_mxfp8_tensor(fc1)
    q2, s2 = quantize_mxfp8_tensor(fc2)
    out[f"{packed_prefix}.w_shared_fc1"] = q1
    out[f"{packed_prefix}.w_shared_fc1_scale"] = s1
    out[f"{packed_prefix}.w_shared_fc2"] = q2
    out[f"{packed_prefix}.w_shared_fc2_scale"] = s2
    return out


def prepare_mindie_bf16_moe_unit(
    raw: dict[str, torch.Tensor],
    *,
    prefix: str,
    hidden_size: int,
    moe_head_dim: int,
    intermediate_size: int,
    num_modality: int,
    routed_rows: int | None = None,
) -> dict[str, torch.Tensor]:
    """Pop raw MoE BF16 tensors and return them in MindIE BF16 d512 kernel layout.

    Routed gate/up are transposed from raw ``[rows, I, D]`` to the kernel's
    right-operand ``[rows, D, I]``; down from ``[rows, D, I]`` to
    ``[rows, I, D]``.  Shared/modality FC1 keeps the stacked ``[gate; up]``
    rows required by the d512 kernel and is stacked to ``N = 1 + num_modality``.
    """
    w13, w2, shared1, shared2, mod1, mod2 = _pop_and_validate_raw_moe(
        raw,
        prefix=prefix,
        hidden_size=hidden_size,
        moe_head_dim=moe_head_dim,
        intermediate_size=intermediate_size,
        num_modality=num_modality,
        routed_rows=routed_rows,
    )
    packed_prefix = f"{prefix}.mindie"
    gate = w13[:, :intermediate_size, :].transpose(1, 2).contiguous()
    up = w13[:, intermediate_size:, :].transpose(1, 2).contiguous()
    down = w2.transpose(1, 2).contiguous()
    fc1 = torch.cat([shared1.unsqueeze(0), mod1.view(num_modality, 2 * intermediate_size, hidden_size)], dim=0).contiguous()
    fc2 = torch.cat([shared2.unsqueeze(0), mod2.view(num_modality, hidden_size, intermediate_size)], dim=0).contiguous()
    return {
        f"{packed_prefix}.w_gate_weight": gate,
        f"{packed_prefix}.w_up_weight": up,
        f"{packed_prefix}.w_down_weight": down,
        f"{packed_prefix}.w_shared_fc1": fc1,
        f"{packed_prefix}.w_shared_fc2": fc2,
    }


def _get_mh_config(
    *,
    num_heads: int,
    head_dim: int,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    hidden_size: int,
    score_func: str,
    route_norm: bool,
    route_scale: float,
):
    key = (
        int(num_heads),
        int(head_dim),
        int(num_experts),
        int(top_k),
        int(intermediate_size),
        int(hidden_size),
        str(score_func),
        bool(route_norm),
        float(route_scale),
    )
    cfg = _MH_CONFIG_CACHE.get(key)
    if cfg is None:
        mindiesd = _load_mindiesd()
        cfg = mindiesd.MHMoEConfig(
            num_heads=int(num_heads),
            head_dim=int(head_dim),
            num_experts=int(num_experts),
            top_k=int(top_k),
            intermediate_size=int(intermediate_size),
            score_func=str(score_func),
            route_norm=bool(route_norm),
            route_scale=float(route_scale),
            hidden_size=int(hidden_size),
        )
        _MH_CONFIG_CACHE[key] = cfg
    return cfg


def _get_parallel_config(*, ep_group_key: int, ep_world_size: int, ep_rank: int):
    """Build the EP-local-view ``MHMoEParallelConfig`` (``None`` when ep_world_size == 1)."""
    if ep_world_size <= 1:
        return None
    key = (int(ep_group_key), int(ep_world_size), int(ep_rank))
    cfg = _PARALLEL_CONFIG_CACHE.get(key)
    if cfg is None:
        from lightx2v.models.networks.magi2.kernels import _get_process_group

        group = _get_process_group(int(ep_group_key))
        if group is None:
            raise ValueError(f"fused_mhmoe head-parallel mode requires a registered ep_group; got ep_group_key={ep_group_key}")
        import torch.distributed as dist

        if dist.get_world_size(group) != ep_world_size or dist.get_rank(group) != ep_rank:
            raise ValueError(f"ep_group geometry mismatch: group has world_size={dist.get_world_size(group)}, rank={dist.get_rank(group)}; expected world_size={ep_world_size}, rank={ep_rank}")
        mindiesd = _load_mindiesd()
        # EP-local view: world_size == head_group == ep_size -> position_size == 1, one exchange
        # group covering all ranks; each rank owns heads [ep_rank*local_heads, (ep_rank+1)*local_heads)
        # matching the EP head-row slice of the packed routed weights.
        cfg = mindiesd.MHMoEParallelConfig(
            head_group=int(ep_world_size),
            exchange_group=group,
            world_size=int(ep_world_size),
            rank=int(ep_rank),
        )
        _PARALLEL_CONFIG_CACHE[key] = cfg
    return cfg


def _check_tensor(name: str, tensor: torch.Tensor, *, device: torch.device, dtype: torch.dtype | None = None) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
    if dtype is not None and tensor.dtype != dtype:
        raise ValueError(f"{name} must be {dtype}, got {tensor.dtype}")
    if tensor.device != device:
        raise ValueError(f"{name} is on {tensor.device}, expected {device}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return tensor


def _check_shape(name: str, tensor: torch.Tensor, expected: tuple[int, ...]) -> None:
    if tuple(tensor.shape) != expected:
        raise ValueError(f"{name} shape must be {expected}, got {tuple(tensor.shape)}")


def fused_mhmoe_forward(
    hidden_states: torch.Tensor,
    *,
    split_weight: torch.Tensor,
    merge_weight: torch.Tensor,
    router_weight: torch.Tensor,
    expert_bias: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    w_gate_scale: torch.Tensor | None = None,
    w_up_scale: torch.Tensor | None = None,
    w_down_scale: torch.Tensor | None = None,
    w_shared_fc1: torch.Tensor,
    w_shared_fc2: torch.Tensor,
    w_shared_fc1_scale: torch.Tensor | None = None,
    w_shared_fc2_scale: torch.Tensor | None = None,
    num_heads: int,
    head_dim: int,
    num_experts: int,
    top_k: int,
    intermediate_size: int,
    hidden_size: int,
    route_scale: float,
    route_norm: bool,
    score_func: str,
    modality_group_sizes: tuple[int, int, int],
    ep_group_key: int,
    ep_world_size: int,
    ep_rank: int,
    layer_idx: int = -1,
    moe_precision: str = QUANT_PRECISION_MIXED,
) -> torch.Tensor:
    """Call MindIE-SD ``fused_mhmoe`` with LightX2V-held weights.

    ``moe_precision="mixed"`` consumes the packed MXFP4/MXFP8 uint8 tensors and
    E8M0 scales produced by :func:`quantize_mindie_moe_unit`.
    ``moe_precision="w8a8"`` consumes all-MXFP8 uint8 tensors and E8M0 scales
    produced by :func:`quantize_mindie_w8a8_moe_unit` (routed packing
    ``mxfp8_e4m3fn`` -> MindIE ``local_moe_ffn_w8a8`` d512).
    ``moe_precision="bf16"`` consumes BF16 tensors laid out by
    :func:`prepare_mindie_bf16_moe_unit` and the BF16 shared expert pair.
    """
    if moe_precision not in VALID_MOE_PRECISIONS:
        raise ValueError(f"moe_precision must be one of {VALID_MOE_PRECISIONS}, got {moe_precision!r}")
    mindiesd = _load_mindiesd()
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2:
        raise ValueError("fused_mhmoe hidden_states must be a 2-D [T, hidden] tensor")
    if hidden_states.dtype != torch.bfloat16:
        raise ValueError(f"fused_mhmoe hidden_states must be torch.bfloat16, got {hidden_states.dtype}")
    device = hidden_states.device
    tokens = int(hidden_states.shape[0])
    _check_shape("hidden_states", hidden_states, (tokens, int(hidden_size)))
    hidden_states = hidden_states.contiguous()

    split_dim = int(num_heads) * int(head_dim)
    if tokens <= 0:
        return torch.zeros((tokens, int(hidden_size)), dtype=hidden_states.dtype, device=device)

    split_weight = _check_tensor("split_weight", split_weight, device=device, dtype=torch.bfloat16)
    merge_weight = _check_tensor("merge_weight", merge_weight, device=device, dtype=torch.bfloat16)
    _check_shape("split_weight", split_weight, (split_dim, int(hidden_size)))
    _check_shape("merge_weight", merge_weight, (int(hidden_size), split_dim))

    if len(modality_group_sizes) != 3:
        raise ValueError(f"modality_group_sizes must have 3 entries (video, audio, text), got {modality_group_sizes!r}")
    groups = tuple(int(modality_group_sizes[i]) for i in range(3))
    if min(groups) < 0 or sum(groups) != tokens:
        raise ValueError(f"modality_group_sizes={groups} must be non-negative and sum to token count {tokens}")

    ep_world_size = int(ep_world_size)
    head_parallel = ep_world_size > 1
    if head_parallel and int(num_heads) % ep_world_size:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by ep_size ({ep_world_size})")
    local_heads = int(num_heads) // ep_world_size if head_parallel else int(num_heads)
    rows = local_heads * int(num_experts)

    if int(head_dim) % MX_GROUP_SIZE or int(intermediate_size) % MX_GROUP_SIZE:
        raise ValueError(f"MX group-32 dimensions required, got head_dim={head_dim}, intermediate_size={intermediate_size}")
    if int(hidden_size) % MX_GROUP_SIZE or (2 * int(intermediate_size)) % MX_GROUP_SIZE:
        raise ValueError(f"MX group-32 dimensions required, got hidden_size={hidden_size}, intermediate_size={intermediate_size}")

    shared_count = 1 + 3
    is_quantized = moe_precision in (QUANT_PRECISION_MIXED, QUANT_PRECISION_W8A8)
    if is_quantized:
        for name, tensor, scale in (
            ("w_gate", w_gate, w_gate_scale),
            ("w_up", w_up, w_up_scale),
            ("w_down", w_down, w_down_scale),
            ("w_shared_fc1", w_shared_fc1, w_shared_fc1_scale),
            ("w_shared_fc2", w_shared_fc2, w_shared_fc2_scale),
        ):
            _check_tensor(name, tensor, device=device, dtype=torch.uint8)
            if scale is None:
                raise ValueError(f"{name}_scale is required for moe_precision={moe_precision!r}")
            _check_tensor(f"{name}_scale", scale, device=device, dtype=torch.uint8)
        # MXFP4 packs two 4-bit values per byte along the inner K axis; MXFP8
        # (all-W8A8) keeps the full inner K width.
        inner_div = 1 if moe_precision == QUANT_PRECISION_W8A8 else 2
        for name, tensor, expected in (
            ("w_gate", w_gate, (rows, int(intermediate_size), int(head_dim) // inner_div)),
            ("w_gate_scale", w_gate_scale, (rows, int(intermediate_size), int(head_dim) // 32)),
            ("w_up", w_up, (rows, int(intermediate_size), int(head_dim) // inner_div)),
            ("w_up_scale", w_up_scale, (rows, int(intermediate_size), int(head_dim) // 32)),
            ("w_down", w_down, (rows, int(head_dim), int(intermediate_size) // inner_div)),
            ("w_down_scale", w_down_scale, (rows, int(head_dim), int(intermediate_size) // 32)),
            ("w_shared_fc1", w_shared_fc1, (shared_count, 2 * int(intermediate_size), int(hidden_size))),
            ("w_shared_fc1_scale", w_shared_fc1_scale, (shared_count, 2 * int(intermediate_size), int(hidden_size) // 32)),
            ("w_shared_fc2", w_shared_fc2, (shared_count, int(hidden_size), int(intermediate_size))),
            ("w_shared_fc2_scale", w_shared_fc2_scale, (shared_count, int(hidden_size), int(intermediate_size) // 32)),
        ):
            _check_shape(name, tensor, expected)
    else:
        for name, tensor, expected in (
            ("w_gate", w_gate, (rows, int(head_dim), int(intermediate_size))),
            ("w_up", w_up, (rows, int(head_dim), int(intermediate_size))),
            ("w_down", w_down, (rows, int(intermediate_size), int(head_dim))),
            ("w_shared_fc1", w_shared_fc1, (shared_count, 2 * int(intermediate_size), int(hidden_size))),
            ("w_shared_fc2", w_shared_fc2, (shared_count, int(hidden_size), int(intermediate_size))),
        ):
            _check_tensor(name, tensor, device=device, dtype=torch.bfloat16)
            _check_shape(name, tensor, expected)
        if any(scale is not None for scale in (w_gate_scale, w_up_scale, w_down_scale, w_shared_fc1_scale, w_shared_fc2_scale)):
            raise ValueError("scales must be None for moe_precision='bf16'")

    router_weight = _check_tensor("router_weight", router_weight, device=device)
    expert_bias = _check_tensor("expert_bias", expert_bias, device=device)
    _check_shape("router_weight", router_weight, (rows, int(head_dim)))
    _check_shape("expert_bias", expert_bias, (rows,))
    if router_weight.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"router_weight dtype must be fp32/bf16/fp16, got {router_weight.dtype}")
    if expert_bias.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise ValueError(f"expert_bias dtype must be fp32/bf16/fp16, got {expert_bias.dtype}")

    mh_config = _get_mh_config(
        num_heads=num_heads,
        head_dim=head_dim,
        num_experts=num_experts,
        top_k=top_k,
        intermediate_size=intermediate_size,
        hidden_size=hidden_size,
        score_func=score_func,
        route_norm=route_norm,
        route_scale=route_scale,
    )
    parallel_config = _get_parallel_config(
        ep_group_key=int(ep_group_key),
        ep_world_size=ep_world_size,
        ep_rank=int(ep_rank),
    )
    layer_id = int(layer_idx) if int(layer_idx) >= 0 else None
    if parallel_config is not None:
        if parallel_config.group_id != int(ep_rank):
            raise ValueError(f"fused_mhmoe head group mismatch: group_id={parallel_config.group_id} vs ep_rank={ep_rank}")
        head_range = (parallel_config.group_id * local_heads, (parallel_config.group_id + 1) * local_heads)
    else:
        head_range = (0, local_heads)

    weight_cls = mindiesd.MHMoEWeight
    if is_quantized:
        packing = "mxfp8_e4m3fn" if moe_precision == QUANT_PRECISION_W8A8 else "mxfp4_e2m1"
        ref_cls = mindiesd.MHMoEQuantWeight
        ref_kwargs = {
            "expert_range": (0, rows),
            "head_range": head_range,
            "layer_id": layer_id,
            "packing": packing,
        }
        gate_ref = ref_cls(weight=w_gate, scale=w_gate_scale, **ref_kwargs)
        up_ref = ref_cls(weight=w_up, scale=w_up_scale, **ref_kwargs)
        down_ref = ref_cls(weight=w_down, scale=w_down_scale, **ref_kwargs)
        shared_spec = mindiesd.SharedExpertWeights(
            w_fc1=w_shared_fc1,
            w_fc2=w_shared_fc2,
            w_fc1_scale=w_shared_fc1_scale,
            w_fc2_scale=w_shared_fc2_scale,
            modality_group_sizes=groups,
        )
    else:
        ref_kwargs = {"expert_range": (0, rows), "head_range": head_range, "layer_id": layer_id}
        gate_ref = weight_cls(tensor=w_gate, **ref_kwargs)
        up_ref = weight_cls(tensor=w_up, **ref_kwargs)
        down_ref = weight_cls(tensor=w_down, **ref_kwargs)
        shared_spec = mindiesd.SharedExpertWeights(
            w_fc1=w_shared_fc1,
            w_fc2=w_shared_fc2,
            modality_group_sizes=groups,
        )

    out = mindiesd.fused_mhmoe(
        hidden_states,
        mh_config=mh_config,
        split_weight=weight_cls(tensor=split_weight),
        split_bias=None,
        merge_weight=weight_cls(tensor=merge_weight),
        merge_bias=None,
        router_weight=router_weight,
        expert_bias=expert_bias,
        gate_weight=gate_ref,
        up_weight=up_ref,
        down_weight=down_ref,
        shared_expert=shared_spec,
        parallel_config=parallel_config,
        token_state=None,
    )

    global _ACTIVE_LOGGED
    if not _ACTIVE_LOGGED:
        import logging

        logging.getLogger(__name__).info(
            "[magi2] mindie fused_mhmoe active: precision=%s layer=%s tokens=%d local_heads=%d experts=%d top_k=%d head_parallel=%s modality_groups=%s",
            moe_precision,
            layer_idx,
            tokens,
            local_heads,
            num_experts,
            top_k,
            head_parallel,
            groups,
        )
        _ACTIVE_LOGGED = True
    if not isinstance(out, torch.Tensor):
        raise RuntimeError(f"fused_mhmoe returned {type(out).__name__}, expected torch.Tensor")
    return out.contiguous()


def clear_mindie_caches() -> None:
    """Drop cached configs (used by tests when process groups are rebuilt)."""
    _MH_CONFIG_CACHE.clear()
    _PARALLEL_CONFIG_CACHE.clear()


__all__ = [
    "NATIVE_MOE_BACKEND",
    "MINDIE_FUSED_MOE_BACKEND",
    "MINDIE_FUSED_BF16_MOE_BACKEND",
    "MINDIE_FUSED_W8A8_MOE_BACKEND",
    "MINDIE_MOE_BACKENDS",
    "VALID_MOE_BACKENDS",
    "MINDIE_RAW_MOE_KEYS",
    "MINDIE_PACKED_LEAF_NAMES",
    "MINDIE_BF16_LEAF_NAMES",
    "MX_GROUP_SIZE",
    "validate_mindie_official_arch",
    "quantize_mxfp4_tensor",
    "quantize_mxfp8_tensor",
    "quantize_mindie_moe_unit",
    "quantize_mindie_w8a8_moe_unit",
    "prepare_mindie_bf16_moe_unit",
    "fused_mhmoe_forward",
    "clear_mindie_caches",
]
