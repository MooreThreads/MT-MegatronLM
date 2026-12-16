# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
"""Megatron Core 5be962670, megatron/core/fusions/fused_bias_swiglu.py.

Extract the forward math called by (Weighted)SwiGLUFunction on packed rows.
The installed jit_fuser preserves the original torch.compile dispatch.
"""

import torch
import torch.nn.functional as F
from megatron.core.jit import jit_fuser


@jit_fuser
def swiglu(y):
    gate, up = torch.chunk(y, 2, -1)
    return F.silu(gate) * up


@jit_fuser
def weighted_swiglu(y, weights):
    dtype = y.dtype
    res = swiglu(y) * weights
    return res.to(dtype)
