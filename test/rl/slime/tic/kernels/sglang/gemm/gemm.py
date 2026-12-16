# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0.
# https://www.apache.org/licenses/LICENSE-2.0
"""SGLang UnquantizedLinearMethod.apply's ordinary, bias-free forward.

Source: /home/dist/projects/RL/qwen3/sglang/
        python/sglang/srt/layers/quantization/unquant.py, line 161.
Source SHA256: ea3f7dfec777b58f0610d2eec36474e8fcc5243cd06a26662b787214ab4fe082

Extract ``F.linear(x, layer.weight, bias)`` with bias=None. B[K,N] is the
mathematical right operand, so layer.weight is B.t() with shape [N,K].
Exclude the optional MUSA GEMV branch, quantization, batch-invariant patches
and tensor-parallel communication. No SGLang import or patch is required.
"""

import torch
import torch.nn.functional as F


def gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return A[M,K] @ B[K,N] through the original F.linear dispatch."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("expected two matrices A[M,K] and B[K,N]")
    return F.linear(a, b.t(), bias=None)
