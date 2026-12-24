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

from typing import Callable, Optional

import torch
import torch.nn.functional as F

from lightx2v.models.networks.magi2_s5000.ops.common.swiglu7 import swiglu7 as fused_swiglu7

from .enum import MLPActivationType


@torch.compile
def high_precision_silu(x, out_dtype: Optional[torch.dtype] = None):
    out_dtype = x.dtype if out_dtype is None else out_dtype
    x = x.to(torch.float32)
    return F.silu(x).to(out_dtype)


@torch.compile
def high_precision_sigmoid(x, out_dtype: Optional[torch.dtype] = None):
    out_dtype = x.dtype if out_dtype is None else out_dtype
    x = x.to(torch.float32)
    return F.sigmoid(x).to(out_dtype)


@torch.compile
def high_precision_gelu(x, out_dtype: Optional[torch.dtype] = None):
    out_dtype = x.dtype if out_dtype is None else out_dtype
    x = x.to(torch.float32)
    return F.gelu(x).to(out_dtype)


def swiglu7(x, alpha: float = 1.702, limit: float = 7.0, out_dtype: Optional[torch.dtype] = None):
    return fused_swiglu7(x, alpha, limit, x.dtype if out_dtype is None else out_dtype)


@torch.compile
def native_swiglu(x, out_dtype: Optional[torch.dtype] = None):
    out_dtype = x.dtype if out_dtype is None else out_dtype
    x = x.to(torch.float32)
    gate, up = x[..., ::2], x[..., 1::2]
    gate = gate * F.silu(up)
    return gate.to(out_dtype)


@torch.compile
def gelu7(x, alpha: float = 1.702, limit: float = 7.0, out_dtype: Optional[torch.dtype] = None):
    out_dtype = x.dtype if out_dtype is None else out_dtype
    x = x.to(torch.float32)
    # Clamp the input values
    x = x.clamp(min=-limit, max=limit)
    out_glu = x * torch.sigmoid(alpha * x)
    return out_glu.to(out_dtype)


@torch.compile
def relu_square(x, out_dtype: Optional[torch.dtype] = None):
    out_dtype = x.dtype if out_dtype is None else out_dtype
    x = x.to(torch.float32)
    return torch.square(F.relu(x)).to(out_dtype)


def create_activation_func(activation_type: MLPActivationType) -> Callable:
    match activation_type:
        case MLPActivationType.RELU:
            return F.relu
        case MLPActivationType.GELU:
            return high_precision_gelu
        case MLPActivationType.SILU:
            return high_precision_silu
        case MLPActivationType.SIGMOID:
            return high_precision_sigmoid
        case MLPActivationType.SWIGLU7:
            return swiglu7
        case MLPActivationType.RELU2:
            return relu_square
        case MLPActivationType.GELU7:
            return gelu7
        case MLPActivationType.NATIVE_SWIGLU:
            return native_swiglu
        case _:
            raise ValueError(f"Unknown activation type: {activation_type}")
