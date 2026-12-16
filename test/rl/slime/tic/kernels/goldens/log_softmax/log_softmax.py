"""Independent FP64 log_softmax reference evaluated on the actual input values."""

import torch
import torch.nn.functional as F


def log_softmax(input: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Compute log_softmax along ``dim`` in FP64 and return FP64.

    Inputs are converted directly to FP64 without modifying the original tensor.
    Output preserves the input shape and device without downcasting or
    precision fallback.
    """
    if not input.is_floating_point():
        raise ValueError("input must be a floating-point tensor")
    if input.ndim < 1:
        raise ValueError("input must have at least 1 dimension")
    return F.log_softmax(input.to(torch.float64), dim=dim)
