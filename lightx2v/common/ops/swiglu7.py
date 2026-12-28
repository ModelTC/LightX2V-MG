# SPDX-License-Identifier: Apache-2.0
import torch

SWIGLU7_ALPHA = 1.702
SWIGLU7_LIMIT = 7.0


def swiglu7_pair(gate, linear):
    gate = gate.float().clamp(max=SWIGLU7_LIMIT)
    return gate * torch.sigmoid(SWIGLU7_ALPHA * gate) * (linear.float().clamp(-SWIGLU7_LIMIT, SWIGLU7_LIMIT) + 1)
