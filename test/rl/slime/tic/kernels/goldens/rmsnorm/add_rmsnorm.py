"""BF16 add + RMSNorm: FP64 golden outputs; separate MUSA FP32 implementation."""

import math

import torch


def _validate_inputs(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    if input.ndim < 1 or input.shape[-1] == 0:
        raise ValueError("input must have a nonempty hidden dimension")
    if residual.shape != input.shape:
        raise ValueError("input and residual must have identical shapes")
    if weight.ndim != 1 or weight.shape[0] != input.shape[-1]:
        raise ValueError("weight must have shape (hidden_size,)")
    if any(t.dtype != torch.bfloat16 for t in (input, residual, weight)):
        raise ValueError("input, residual and weight must be BF16")
    if residual.device != input.device or weight.device != input.device:
        raise ValueError("input, residual and weight must share a device")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")


def add_rmsnorm(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    return_aux: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Return FP64 ``(normalized, residual_sum)`` without modifying inputs.

    Input and residual have shape ``(..., H)``; weight has shape ``(H,)``.
    All three tensors must be BF16 and share a device supporting PyTorch
    FP64 operations. Addition, mean square, inverse RMS and weight scaling
    use FP64. Normalization uses the unrounded FP64 residual sum; each
    output remains FP64 at return and preserves the input shape
    and device. There is no precision fallback.

    With return_aux=True, append FP64 ``rstd`` (shape input.shape[:-1])
    and ``residual_sum_fp32`` (shape input.shape). Both are computed from
    the unrounded FP64 sum, providing references for forward caches used
    by backward. The residual_sum_fp32 name describes the tested cache;
    its golden reference remains FP64. The default return arity stays two.
    """
    _validate_inputs(input, residual, weight, eps)
    added = input.to(torch.float64) + residual.to(torch.float64)
    w = weight.to(torch.float64)
    inv_rms = (added.square().mean(dim=-1, keepdim=True) + eps).sqrt().reciprocal()
    normalized = added * inv_rms * w
    residual_sum = added
    if return_aux:
        return normalized, residual_sum, inv_rms.squeeze(-1), residual_sum
    return normalized, residual_sum


def add_rmsnorm_musa(
    input: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return MUSA FP32 ``(normalized, residual_sum)`` from BF16 inputs.

    Import torch_musa and place inputs on MUSA before calling. Addition,
    reduction and normalization use FP32, without rounding the residual
    sum to BF16. Inputs are neither modified nor moved to CPU. FP32
    arithmetic can differ from the FP64 golden.
    """
    _validate_inputs(input, residual, weight, eps)
    if input.device.type != "musa":
        raise ValueError("input, residual and weight must be on MUSA")
    added = input.to(torch.float32) + residual.to(torch.float32)
    w = weight.to(torch.float32)
    inv_rms = (added.square().mean(dim=-1, keepdim=True) + eps).sqrt().reciprocal()
    return added * inv_rms * w, added
