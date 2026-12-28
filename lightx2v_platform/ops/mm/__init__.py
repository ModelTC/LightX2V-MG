"""Device-specific matrix multiplication helpers."""

import torch
import torch.nn.functional as F

from lightx2v_platform.base import global_var


def linear_out(x, weight, out):
    # MACA 3.9 can give different FP32 sums on repeated short projections.
    if global_var.PLATFORM == "metax_cuda" and x.dtype == torch.float32 and len(x) < 1024:
        padded = F.pad(x, (0, 0, 0, 1024 - len(x)))
        return out.copy_(F.linear(padded, weight)[: len(x)])
    return torch.mm(x, weight.t(), out=out)
