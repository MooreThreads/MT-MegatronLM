"""Ordinary bias-free GEMM through the native PyTorch device dispatch."""

import torch


def gemm(a: torch.Tensor, b: torch.Tensor, *, out: torch.Tensor | None = None) -> torch.Tensor:
    return torch.mm(a, b, out=out)
