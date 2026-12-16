# Copyright (c) 2024, NVIDIA CORPORATION. All rights reserved.
"""Megatron MUSA ordinary GEMM forward, without bias or communication.

Source: /home/dist/projects/RL/qwen3/megatron-lm-musa-patch/
        musa_patch/linear_with_grad_accumulation_and_async_allreduce.py
        LinearWithGradAccumulationAndAsyncCommunication.forward, line 72.
Source SHA256: 9194d453049473cef412b249acd7d99b85f794e95ac2524b27db66b1446993d3

Extract only ``torch.matmul(total_input, weight.t())``. Here A is total_input
and B is weight.t(), so callers pass the mathematical right operand [K,N].
This is not TransformerEngine, grouped GEMM, or Megatron's custom backward.
No monkey patch is installed; PyTorch selects the underlying device kernel.
"""

import torch


def gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return A[M,K] @ B[K,N], retaining the input dtype and device."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("expected two matrices A[M,K] and B[K,N]")
    return torch.matmul(a, b)
