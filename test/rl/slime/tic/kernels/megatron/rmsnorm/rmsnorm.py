# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
"""Megatron Core v0.19.1 (5be962670) TENorm RMSNorm forward path via TransformerEngine.

Source: Megatron-LM/megatron/core/extensions/transformer_engine.py::TENorm
        -> transformer_engine.pytorch.ops.basic.rmsnorm.RMSNorm (native non-aligned path).
"""

import torch
from transformer_engine.pytorch.cpp_extensions import rmsnorm_fwd
from transformer_engine.pytorch.constants import TE_DType


def rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    zero_centered_gamma: bool = False,
) -> torch.Tensor:
    """Normalize input[..., H] via TE rmsnorm_fwd (non-aligned Megatron TENorm path)."""
    orig_shape = input.shape
    x = input.contiguous().view(-1, weight.numel())
    y, _, _ = rmsnorm_fwd(
        x,
        weight.contiguous(),
        eps,
        None,
        None,
        TE_DType[x.dtype],
        0,
        zero_centered_gamma,
    )
    return y.view(orig_shape)
