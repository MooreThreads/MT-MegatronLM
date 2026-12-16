# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0.
# https://www.apache.org/licenses/LICENSE-2.0
"""SGLang RMSNorm forward on MUSA (with residual), aligned to 021-32B sglang (b659096f8c).

Source: sglang/python/sglang/srt/layers/layernorm.py::RMSNorm.forward_cuda
        -> sglang.srt.hardware_backend.musa.jit_kernel.csrc.norm.fused_add_rmsnorm
"""

import torch
from sglang.srt.hardware_backend.musa.jit_kernel.csrc.norm import (
    fused_add_rmsnorm as sgl_fused_add_rmsnorm,
)


def fused_add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (normalized, residual_sum), preserving SGLang in-place semantics."""
    if not input.is_contiguous():
        input = input.contiguous()
    sgl_fused_add_rmsnorm(input, residual, weight.data, eps)
    return input, residual
