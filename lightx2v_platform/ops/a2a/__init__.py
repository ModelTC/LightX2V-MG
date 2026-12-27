# SPDX-License-Identifier: Apache-2.0
from lightx2v_platform.ops.utils.backend import triton_platform


def get_ulysses_qkv(x):
    if triton_platform(x.device) == "cuda":
        from .nvidia import ulysses_qkv

        return ulysses_qkv
