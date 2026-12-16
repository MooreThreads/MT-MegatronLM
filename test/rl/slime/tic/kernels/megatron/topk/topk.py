# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
"""Megatron's unfused softmax routing, before dense scatter.

Source: megatron/core/transformer/moe/moe_utils.py::topk_routing_with_score_function
Top-7 uses pre-softmax routing. Top-8 applies softmax to selected logits.
"""

import torch


def topk(logits: torch.Tensor, k: int = 8):
    """Return compact weights in the input dtype and native INT64 IDs."""
    if k == 7:
        scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
        weights, indices = torch.topk(scores, k, dim=1)
    elif k == 8:
        scores, indices = torch.topk(logits, k, dim=1)
        weights = torch.softmax(scores, dim=-1, dtype=torch.float32)
    else:
        raise ValueError(f"unsupported k={k}")
    return weights.type_as(logits), indices
