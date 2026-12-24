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

"""Grouped FP8 linear of the SmoothQuant W8A8 checkpoints: FP8 weights, per-token dynamic FP8 activations."""

import torch
from torch.distributed.tensor import DTensor, Shard
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from torch.nn import Parameter

from lightx2v.models.networks.magi2_s5000.common.accelerator import PLATFORM
from lightx2v.models.networks.magi2_s5000.ops import pack_swiglu7_up_gate_fp8
from lightx2v.models.networks.magi2_s5000.model.magi2.quant.fp8_dynamic_token import fp8_grouped_per_token_dynamic_linear, fp8_packed_swiglu7_mlp


def _shards_pack_alone(weight: DTensor) -> bool:
    """Whether every rank's Shard(0) rows of *weight* pack on their own, the whole weight packing too. Shards start
    at multiples of the first, longest one's rows, so its packing decides for all, and every rank of the mesh comes
    to the same answer."""
    first = (-(-weight.shape[0] // weight.device_mesh.size()), *weight.shape[1:])
    return all(
        pack_swiglu7_up_gate_fp8(torch.empty(shape, dtype=weight.dtype, device="meta"), 1) is not None
        for shape in (weight.shape, first)
    )


@torch.no_grad()
def _packed_rows_of_whole(weight: DTensor) -> torch.Tensor | None:
    """This rank's Shard(0) rows of the whole Gate/Up *weight* packed, or ``None`` where the device packs no weight
    of that shape. It gathers the weight, so every rank of the mesh must call it, as they do for shards that split a
    block alike."""
    local, mesh = weight._local_tensor, weight.device_mesh
    if pack_swiglu7_up_gate_fp8(torch.empty(weight.shape, dtype=local.dtype, device="meta"), 1) is None:
        return None
    # Gathered as bytes: not every collective backend takes FP8.
    whole = (
        DTensor.from_local(
            local.view(torch.uint8).to(PLATFORM.device()),
            mesh,
            weight.placements,
            run_check=False,
            shape=weight.shape,
            stride=weight.stride(),
        )
        .full_tensor()
        .view(local.dtype)
    )
    _, (start, *_) = compute_local_shape_and_global_offset(weight.shape, mesh, weight.placements)
    return pack_swiglu7_up_gate_fp8(whole, 1).flatten(0, 1)[start : start + local.shape[0]].to(local.device)


class Fp8GroupedLinear(torch.nn.Module):
    """FP8 linear for fixed modality groups with SmoothQuant scaling.

    Weights use [G*N,K] layout with independent modality scales; activations are
    quantized per token at runtime and run through the device's row-wise FP8 GEMM.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        num_experts: int = 1,
        bias: bool = False,
        dtype: torch.dtype | None = None,
        device=None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.num_experts = num_experts
        self.num_patterns = 1
        self.output_dtype = dtype or torch.bfloat16
        self._up_gate_packed = False

        self.weight = Parameter(
            torch.empty(num_experts * out_features, in_features, dtype=torch.float8_e4m3fn, device=device), requires_grad=False
        )
        self.weight_scale = Parameter(torch.empty(num_experts, dtype=torch.float32, device=device), requires_grad=False)
        self.input_scale = Parameter(torch.empty(num_experts, dtype=torch.float32, device=device), requires_grad=False)
        self.div_scale = Parameter(
            torch.empty(num_experts, in_features, dtype=torch.float32, device=device), requires_grad=False
        )
        # The row-wise GEMM reads a contiguous weight scale for every output channel, derived from the checkpoint's
        # per-tensor scale without persisting a new checkpoint key.
        self.register_buffer(
            "_rowwise_weight_scale",
            torch.empty(num_experts, out_features, dtype=torch.float32, device=device),
            persistent=False,
        )
        self.register_load_state_dict_post_hook(self._refresh_rowwise_weight_scale_after_load)

        if bias:
            self.bias = Parameter(
                torch.empty(num_experts * out_features, dtype=self.output_dtype, device=device), requires_grad=False
            )
        else:
            self.register_parameter("bias", None)

    @torch.no_grad()
    def _refresh_rowwise_weight_scale(self) -> None:
        scales = self.weight_scale[:, None].expand_as(self._rowwise_weight_scale)
        if self._rowwise_weight_scale.is_meta or self._rowwise_weight_scale.device != scales.device:
            self._rowwise_weight_scale = scales.contiguous()
        else:
            self._rowwise_weight_scale.copy_(scales)

    def _refresh_rowwise_weight_scale_after_load(self, module, incompatible_keys) -> None:
        del module, incompatible_keys
        self._refresh_rowwise_weight_scale()

    def _group_token_counts(self, input: torch.Tensor, modality_dispatcher) -> list[int]:
        if self.num_experts == 1:
            return [input.shape[0]]
        if modality_dispatcher is None:
            raise ValueError("modality_dispatcher is required when num_experts > 1")
        if isinstance(modality_dispatcher, torch.Tensor):
            token_counts = [int(v) for v in modality_dispatcher.detach().cpu().tolist()]
        elif isinstance(modality_dispatcher, list):
            token_counts = [int(v) for v in modality_dispatcher]
        else:
            token_counts = [int(v) for v in modality_dispatcher.group_size_cpu]
        if len(token_counts) != self.num_experts:
            raise ValueError(f"Expected {self.num_experts} modality token counts, got {len(token_counts)}")
        return token_counts

    def forward(self, input: torch.Tensor, modality_dispatcher=None, gather_ids: torch.Tensor | None = None) -> torch.Tensor:
        # Reorder tokens into modality-contiguous order before group dispatch.
        if gather_ids is not None:
            input = input.index_select(0, gather_ids.to(input.device))

        assert not self._up_gate_packed, "a packed Gate/Up weight runs only forward_gate_up_swiglu7"
        token_counts = self._group_token_counts(input, modality_dispatcher)
        # Read every Parameter exactly ONCE per forward and pass it down as an explicit tensor.
        weight, input_scale, div_scale, bias = self.weight, self.input_scale, self.div_scale, self.bias
        return fp8_grouped_per_token_dynamic_linear(
            input,
            weight,
            div_scale,
            input_scale,
            self._rowwise_weight_scale,
            bias,
            token_counts,
            self.out_features,
            self.output_dtype,
        )

    @torch.no_grad()
    def pack_up_gate(self) -> bool:
        """Reorder this Gate/Up weight in place, wherever it is stored, for the device's ``packed_swiglu7_gate_up_fp8``
        where it has one, and report whether it did; only that kernel reads the weight from then on, so
        :meth:`forward` must not run after. The reorder stays within blocks of 128 rows, which no expert's rows split:
        where no SimpleFSDP rank's Shard(0) rows split one either, each rank reorders its rows alone, else every rank
        cuts its rows from the whole weight packed, so either way the gathered weight comes out packed."""
        if self._up_gate_packed or not self.fuses_swiglu7():
            return self._up_gate_packed
        # SimpleFSDP's ``weight`` getter gathers a copy; the registered DTensor holds this rank's rows.
        param = self._parameters["weight"]
        weight = param._local_tensor if isinstance(param, DTensor) else param.data
        if isinstance(param, DTensor) and param.placements == (Shard(0),) and not _shards_pack_alone(param):
            packed = _packed_rows_of_whole(param)
        else:
            packed = pack_swiglu7_up_gate_fp8(weight, 1)
        if packed is not None:
            weight.copy_(packed.view_as(weight))
            self._up_gate_packed = True
        return self._up_gate_packed

    def forward_gate_up_swiglu7(self, input: torch.Tensor, up_gate: "Fp8GroupedLinear", modality_dispatcher=None):
        """``forward(swiglu7(up_gate(input)))`` with the hidden only ever FP8, on an *up_gate* whose weight
        :meth:`pack_up_gate` reordered: its GEMM applies SwiGLU7 and this projection's quantizer in one epilogue, so
        neither the (rows, 2 * intermediate) pre-activation nor the BF16 hidden is written, and this GEMM promotes
        the hidden's scale every 128 columns of K instead of once a row: see :func:`fp8_packed_swiglu7_mlp`."""
        return fp8_packed_swiglu7_mlp(
            input,
            up_gate.weight.view(up_gate.num_experts, up_gate.out_features, -1),
            up_gate.div_scale,
            up_gate.input_scale,
            up_gate.weight_scale,
            self.weight,
            self._inv_div_scale,
            self.input_scale,
            self._blockwise_weight_scale,
            self._group_token_counts(input, modality_dispatcher),
            self.in_features,
            self.out_features,
        )

    def fused_hidden_fits(self) -> bool:
        """Whether :meth:`forward_gate_up_swiglu7` may read this projection's weight in 128x128 blocks."""
        return not (self.in_features % 128 or self.out_features % 128)

    @torch.no_grad()
    def prepare_fused_hidden(self) -> None:
        """Derive what :meth:`forward_gate_up_swiglu7` reads in place of a row-wise scale, on shapes that
        :meth:`fused_hidden_fits`: this projection's SmoothQuant divisors as the reciprocals its epilogue multiplies
        by, and its per-tensor weight scale as the 128x128 blocks a blockwise GEMM reads."""
        blocks = (self.num_experts, self.out_features // 128, self.in_features // 128)
        self.register_buffer("_inv_div_scale", self.div_scale.reciprocal().contiguous(), persistent=False)
        self.register_buffer(
            "_blockwise_weight_scale", self.weight_scale[:, None, None].expand(blocks).contiguous(), persistent=False
        )

    def fuses_swiglu7(self) -> bool:
        """Whether this projection's input may come quantized from a SwiGLU7 fused upstream: a BF16 output, with no
        hook to observe the calls the fusion skips."""
        return self.output_dtype == torch.bfloat16 and not (self._forward_hooks or self._forward_pre_hooks)
