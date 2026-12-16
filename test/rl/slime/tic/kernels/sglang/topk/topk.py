# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0.
# https://www.apache.org/licenses/LICENSE-2.0
"""SGLang MUSA routing kernels for Top-7 and renormalized Top-8."""

import torch
from sglang.srt.hardware_backend.musa.jit_kernel import grouped_topk_softmax_tilelang, topk_softmax


def topk(logits: torch.Tensor, k: int = 8):
    """Return FP32 weights and INT32 IDs before routing scaling."""
    if k == 7:
        return grouped_topk_softmax_tilelang(logits, k, 1, 1, False)
    if k != 8:
        raise ValueError(f"unsupported k={k}")
    weights = torch.empty(logits.shape[0], k, dtype=torch.float32, device=logits.device)
    indices = torch.empty(logits.shape[0], k, dtype=torch.int32, device=logits.device)
    topk_softmax(weights, indices, logits, True)
    return weights, indices
