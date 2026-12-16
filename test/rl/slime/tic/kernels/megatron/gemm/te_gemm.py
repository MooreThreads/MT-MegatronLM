"""BF16 forward GEMM used by Transformer Engine Linear on MUSA."""

import torch
from transformer_engine.pytorch.module import linear


def gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # TE's TN convention takes the contiguous weight [N,K] first.
    out, *_ = linear.general_gemm(b.t().contiguous(), a, out_dtype=a.dtype,
                                 layout="TN", use_split_accumulator=linear._2X_ACC_FPROP)
    return out
