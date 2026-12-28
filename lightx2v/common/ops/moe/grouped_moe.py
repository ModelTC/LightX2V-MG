# SPDX-License-Identifier: Apache-2.0
from lightx2v_platform.base.global_var import PLATFORM


def get_grouped_moe():
    if PLATFORM != "cambricon_mlu":
        raise ValueError(f"Grouped multi-head MoE is unavailable on {PLATFORM}")
    from lightx2v_platform.ops.moe.cambricon_mlu.grouped_moe import grouped_moe

    return grouped_moe
