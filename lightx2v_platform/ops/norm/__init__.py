# SPDX-License-Identifier: Apache-2.0
from lightx2v_platform.ops.utils.backend import triton_platform


def get_mhc(x):
    if triton_platform(x.device) == "cuda":
        from .nvidia import mhc

        return mhc


def get_unscaled_rms(x):
    if triton_platform(x.device) == "cuda":
        from .nvidia.rms_norm import unscaled_rms

        return unscaled_rms
