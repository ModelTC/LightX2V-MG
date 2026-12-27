from importlib import import_module

import torch
import torch.nn.functional as F

from lightx2v_platform.ops.moe.template import (
    FusedMoEActivation,
    FusedMoETemplate,
    normalize_fused_moe_inputs,
    validate_fused_moe_output,
    validate_packed_local_experts,
)
from lightx2v_platform.registry_factory import PLATFORM_FUSED_MOE_REGISTER


def _load_metax_moe_ops():
    if not torch.cuda.is_available():
        raise RuntimeError("metax_mctlass_moe requires an available MetaX CUDA device; check the MACA runtime or use moe_backend='torch_expert_loop'")
    try:
        import_module("mcoplib._moe_C")
        mctlass_ex = import_module("mctlassEx")
    except (ImportError, OSError, RuntimeError) as error:
        raise RuntimeError("metax_mctlass_moe requires the MetaX mcoplib and mctlassEx extensions; install matching MACA/PyTorch packages or use moe_backend='torch_expert_loop'") from error

    fused_moe_gemm = getattr(mctlass_ex, "FusedMoeGEMM", None)
    if fused_moe_gemm is None:
        raise RuntimeError("metax_mctlass_moe requires mctlassEx.FusedMoeGEMM; install a compatible mctlassEx package or use moe_backend='torch_expert_loop'")
    try:
        align_op = torch.ops._moe_C.moe_align_block_size
        sum_op = torch.ops._moe_C.moe_sum
    except AttributeError as error:
        raise RuntimeError("metax_mctlass_moe requires mcoplib _moe_C routing operators; install a compatible mcoplib package or use moe_backend='torch_expert_loop'") from error
    return fused_moe_gemm(), align_op, sum_op


@PLATFORM_FUSED_MOE_REGISTER("metax_mctlass_moe")
class MetaxMctlassFusedMoE(FusedMoETemplate):
    """MetaX BF16 local MoE built from MCTlass grouped GEMM kernels."""

    def __init__(
        self,
        fc1_weight: torch.Tensor,
        fc2_weight: torch.Tensor,
        activation: FusedMoEActivation,
        fc1_bias: torch.Tensor | None = None,
        fc2_bias: torch.Tensor | None = None,
    ):
        super().__init__()
        if activation != "gelu":
            raise ValueError(f"unsupported MetaX MCTlass fused MoE activation {activation!r}; expected 'gelu'")

        validate_packed_local_experts(
            fc1_weight,
            fc2_weight,
            activation,
            fc1_bias,
            fc2_bias,
        )
        if fc1_weight.dtype != torch.bfloat16:
            raise TypeError(f"MetaX MCTlass fused MoE supports only torch.bfloat16 weights; got {fc1_weight.dtype}. Use a BF16 model or moe_backend='torch_expert_loop'")

        self.register_parameter("grouped_fc1_weight", fc1_weight.contiguous())
        self.register_parameter("grouped_fc2_weight", fc2_weight.contiguous())
        self.register_parameter("grouped_fc1_bias", None if fc1_bias is None else fc1_bias.contiguous())
        self.register_parameter("grouped_fc2_bias", None if fc2_bias is None else fc2_bias.contiguous())

        self.activation = activation
        self.num_experts = int(fc1_weight.shape[0])
        self.input_size = int(fc1_weight.shape[2])
        self.intermediate_size = int(fc2_weight.shape[2])
        self.output_size = int(fc2_weight.shape[1])
        self._gemm = MctlassExpertGemm(self.num_experts)

    @property
    def weight_device(self):
        return self.grouped_fc1_weight.device

    @property
    def weight_dtype(self):
        return self.grouped_fc1_weight.dtype

    @torch.no_grad()
    def apply(
        self,
        input: torch.Tensor,
        token_selected_experts: torch.Tensor,
        token_final_scales: torch.Tensor,
        output: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if token_selected_experts.dtype not in {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}:
            raise TypeError(f"token_selected_experts must have an integer dtype, got {token_selected_experts.dtype}")
        if not token_final_scales.is_floating_point():
            raise TypeError(f"token_final_scales must have a floating-point dtype, got {token_final_scales.dtype}")

        input, token_selected_experts, token_final_scales = normalize_fused_moe_inputs(input, token_selected_experts, token_final_scales)
        if not input.is_cuda:
            raise ValueError(f"MetaX MCTlass fused MoE requires CUDA input, got {input.device}")
        if input.shape[1] != self.input_size:
            raise ValueError(f"input hidden size must be {self.input_size}, got {input.shape[1]}")
        if input.device != self.weight_device:
            raise ValueError(f"input and MetaX MCTlass fused MoE weights must be on the same device, got input={input.device} and weights={self.weight_device}")
        if input.dtype != torch.bfloat16:
            raise TypeError(f"MetaX MCTlass fused MoE supports only torch.bfloat16 input; got {input.dtype}. Use a BF16 model or moe_backend='torch_expert_loop'")

        top_k = token_selected_experts.shape[1]
        if top_k < 1 or top_k > self.num_experts:
            raise ValueError(f"top_k must be between 1 and {self.num_experts}, got {top_k}")
        output_shape = (input.shape[0], self.output_size)
        validate_fused_moe_output(output, shape=output_shape, dtype=input.dtype, device=input.device)
        result = output if output is not None else torch.empty(output_shape, dtype=input.dtype, device=input.device)
        if input.shape[0] == 0:
            return result

        stage1_output, layout = self._gemm(input, self.grouped_fc1_weight, token_selected_experts, token_final_scales, top_k, bias=self.grouped_fc1_bias)
        hidden = F.gelu(stage1_output, approximate="none").reshape(-1, self.intermediate_size).contiguous()
        del stage1_output
        stage2_output, _ = self._gemm(
            hidden,
            self.grouped_fc2_weight,
            token_selected_experts,
            token_final_scales,
            1,
            layout=layout,
            bias=self.grouped_fc2_bias,
            mul_routed_weight=True,
        )
        self._gemm.sum(stage2_output, result)
        return result


class MctlassExpertGemm:
    """Grouped BF16 projection with reusable routing for the second expert projection."""

    def __init__(self, num_experts: int):
        self.num_experts = num_experts
        self._mctlass_moe_gemm, self._align_op, self.sum = _load_metax_moe_ops()
        self._kernel_block_sizes = {}

    def _get_kernel_block_size(
        self,
        input: torch.Tensor,
        weight: torch.Tensor,
        output: torch.Tensor,
        top_k: int,
        mul_routed_weight: bool,
        stage: str,
    ) -> int:
        cache_key = (
            stage,
            input.shape[0],
            input.shape[1],
            weight.shape[1],
            top_k,
            input.dtype,
            input.device,
        )
        if cache_key in self._kernel_block_sizes:
            return self._kernel_block_sizes[cache_key]

        block_size = int(
            self._mctlass_moe_gemm.get_kernel_m(
                input,
                weight,
                output,
                self.num_experts,
                input.shape[0],
                weight.shape[1],
                input.shape[1],
                top_k,
                mul_weight=mul_routed_weight,
            )
        )
        if block_size <= 0:
            raise RuntimeError(f"MetaX MCTlass fused MoE found no {stage} kernel for the requested shape")
        self._kernel_block_sizes[cache_key] = block_size
        return block_size

    def _align_routes(
        self,
        token_selected_experts: torch.Tensor,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        route_count = token_selected_experts.numel()
        max_padded_routes = route_count + self.num_experts * (block_size - 1)
        if route_count < self.num_experts:
            max_padded_routes = min(route_count * block_size, max_padded_routes)

        sorted_token_ids = torch.empty(max_padded_routes, dtype=torch.int32, device=token_selected_experts.device)
        expert_ids = torch.empty(
            (max_padded_routes + block_size - 1) // block_size,
            dtype=torch.int32,
            device=token_selected_experts.device,
        )
        num_tokens_post_padded = torch.empty(1, dtype=torch.int32, device=token_selected_experts.device)
        self._align_op(
            token_selected_experts,
            self.num_experts,
            block_size,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            None,
        )
        return sorted_token_ids, expert_ids, num_tokens_post_padded

    def __call__(self, x, weight, ids, scales, top_k, *, layout=None, bias=None, mul_routed_weight=False):
        output = x.new_empty((*ids.shape, weight.size(1)))
        stage = "stage-1" if layout is None else "stage-2"
        block = self._get_kernel_block_size(x, weight, output, top_k, mul_routed_weight, stage)
        if layout is None or block != layout[0]:
            layout = block, self._align_routes(ids, block)
        tokens, experts, padded = layout[1]
        self._mctlass_moe_gemm(
            x.shape[0],
            weight.shape[1],
            x.shape[1],
            self.num_experts,
            tokens.numel(),
            top_k,
            x,
            weight,
            output,
            None,
            None,
            bias,
            scales.reshape(-1, top_k),
            tokens,
            experts,
            padded,
            mul_routed_weight,
        )
        return output, layout


__all__ = ["MctlassExpertGemm", "MetaxMctlassFusedMoE"]
