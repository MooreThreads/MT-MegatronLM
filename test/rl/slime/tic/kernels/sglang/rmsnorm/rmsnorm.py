# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0.
# https://www.apache.org/licenses/LICENSE-2.0
"""SGLang RMSNorm forward on MUSA (without residual), aligned to 021-32B sglang (b659096f8c).

Source: sglang/python/sglang/srt/layers/layernorm.py::RMSNorm.forward_cuda
        -> sglang.srt.hardware_backend.musa.jit_kernel.csrc.norm.rmsnorm
"""

import torch
from sglang.srt.hardware_backend.musa.jit_kernel.csrc.norm import rmsnorm as sgl_rmsnorm


def rmsnorm(
    input: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """input: [..., H], weight: [H]. Calls SGLang MUSA JIT rmsnorm kernel."""
    needs_reshape = input.dim() != 2
    original_shape = input.shape
    x = input.contiguous().reshape(-1, original_shape[-1]) if needs_reshape else input.contiguous()
    out = sgl_rmsnorm(x, weight.data, eps)
    return out.reshape(original_shape) if needs_reshape else out
