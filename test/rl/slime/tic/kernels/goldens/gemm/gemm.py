"""BF16 bias-free GEMM: FP64 golden and a separate MUSA FP32 reference."""

import torch


def _validate_inputs(a: torch.Tensor, b: torch.Tensor) -> None:
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != b.shape[0]:
        raise ValueError("expected A[M,K] and B[K,N]")
    if min(*a.shape, *b.shape) <= 0:
        raise ValueError("matrix dimensions must be nonempty")
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise ValueError("A and B must be BF16")
    if a.device != b.device:
        raise ValueError("A and B must share a device")


def gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute A[M,K] @ B[K,N] in FP64 and return FP64 [M,N].

    Inputs are the actual quantized BF16 values. Preserve their device and
    accept contiguous or transposed matrices without modifying either input.
    No bias, batching, output downcast or precision fallback is applied.
    The accuracy suite explicitly calls this function with CPU tensors.
    """
    _validate_inputs(a, b)
    return torch.mm(a.to(torch.float64), b.to(torch.float64))


def gemm_musa(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Compute/return FP32 on MUSA; this is not the FP64 golden.

    The caller must import torch_musa and place both BF16 inputs on MUSA.
    """
    _validate_inputs(a, b)
    if a.device.type != "musa":
        raise ValueError("A and B must be on MUSA")
    return torch.mm(a.to(torch.float32), b.to(torch.float32))
