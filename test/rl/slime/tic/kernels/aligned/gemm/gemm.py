"""Aligned MUSA GEMM controlled by TE_BATCH_INVARIANT_GEMM / TORCH_MUDNN_BATCH_INVARIANT_GEMM."""

from contextlib import contextmanager
import os

import torch
import torch_musa  # noqa: F401
from transformer_engine.pytorch.module import linear


@contextmanager
def _batch_invariant_env():
    prev_te = os.environ.get("TE_BATCH_INVARIANT_GEMM")
    prev_torch = os.environ.get("TORCH_MUDNN_BATCH_INVARIANT_GEMM")
    prev_mudnn = torch.backends.mudnn.batch_invariant
    os.environ["TE_BATCH_INVARIANT_GEMM"] = "1"
    os.environ["TORCH_MUDNN_BATCH_INVARIANT_GEMM"] = "1"
    torch.backends.mudnn.batch_invariant = True
    try:
        yield
    finally:
        torch.backends.mudnn.batch_invariant = prev_mudnn
        if prev_te is None:
            os.environ.pop("TE_BATCH_INVARIANT_GEMM", None)
        else:
            os.environ["TE_BATCH_INVARIANT_GEMM"] = prev_te
        if prev_torch is None:
            os.environ.pop("TORCH_MUDNN_BATCH_INVARIANT_GEMM", None)
        else:
            os.environ["TORCH_MUDNN_BATCH_INVARIANT_GEMM"] = prev_torch


def gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return A[M,K] @ B[K,N] via muDNN batch-invariant GEMM (TORCH_MUDNN_BATCH_INVARIANT_GEMM=1)."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("expected two matrices A[M,K] and B[K,N]")
    with _batch_invariant_env():
        return torch.mm(a, b)


def te_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return A[M,K] @ B[K,N] via TE general_gemm with TE_BATCH_INVARIANT_GEMM=1."""
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("expected two matrices A[M,K] and B[K,N]")
    with _batch_invariant_env():
        out, *_ = linear.general_gemm(
            b.t().contiguous(),
            a,
            out_dtype=a.dtype,
            layout="TN",
            use_split_accumulator=linear._2X_ACC_FPROP,
        )
        return out


__all__ = ["gemm", "te_gemm"]
