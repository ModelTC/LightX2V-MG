# SPDX-License-Identifier: Apache-2.0
from importlib.util import find_spec

from lightx2v_platform.base.global_var import AI_DEVICE, PLATFORM

TRITON_PLATFORM = PLATFORM if find_spec("triton") is not None else None
if PLATFORM == "cambricon_mlu" and find_spec("torch_mlu_ops") is None:
    TRITON_PLATFORM = None


def triton_platform(device):
    """Identify the active Triton backend, including vendors sharing the CUDA device type."""
    return TRITON_PLATFORM if device.type == AI_DEVICE else None
