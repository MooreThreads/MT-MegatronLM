# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.
"""Megatron Core v0.19.1 (5be962670) residual add + TENorm RMSNorm path.

Source: Megatron-LM/megatron/core/fusions/fused_bias_dropout.py::_bias_dropout_add_func
        + Megatron-LM/megatron/core/extensions/transformer_engine.py::TENorm (TE rmsnorm_fwd).
"""

import torch
from transformer_engine.pytorch.cpp_extensions import rmsnorm_fwd
from transformer_engine.pytorch.constants import TE_DType


def fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    zero_centered_gamma: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (normalized, residual_sum) without mutating inputs."""
    residual = residual if residual.dtype == input.dtype else residual.to(input.dtype)
    residual = residual + input
    orig_shape = residual.shape
    x = residual.contiguous().view(-1, weight.numel())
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
    return y.view(orig_shape), residual
