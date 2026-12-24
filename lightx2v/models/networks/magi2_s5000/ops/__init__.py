# Copyright (c) 2025 SandAI. All Rights Reserved.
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

"""Kernel ops: top-level modules are the entries model and quantization code calls, subpackages the kernels
behind them.

- ``attention`` / ``gemm`` / ``moe`` / ``swiglu``: the entries, each one kernel call.
- ``musa``: the MUSA kernels (MATE, and ``.mu`` sources JIT-compiled through TVM-FFI).
- ``common``: the device-portable kernels (torch / Triton) the MUSA path also runs.
"""

from .gemm import fp8_blockwise_grouped_gemm, fp8_rowwise_grouped_gemm
from .moe import mh_moe_router_logits, mh_moe_topk, mh_moe_w8a8_experts, mh_moe_w8a8_max_rows, prepare_mh_moe_w8a8_
from .swiglu import pack_swiglu7_up_gate_fp8, packed_swiglu7_gate_up_fp8

__all__ = [
    "fp8_blockwise_grouped_gemm",
    "fp8_rowwise_grouped_gemm",
    "mh_moe_router_logits",
    "mh_moe_topk",
    "mh_moe_w8a8_experts",
    "mh_moe_w8a8_max_rows",
    "pack_swiglu7_up_gate_fp8",
    "packed_swiglu7_gate_up_fp8",
    "prepare_mh_moe_w8a8_",
]
