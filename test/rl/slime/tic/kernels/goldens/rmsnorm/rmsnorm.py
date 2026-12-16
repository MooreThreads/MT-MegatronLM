"""BF16 RMSNorm: FP64 golden outputs; separate MUSA FP32 implementation."""

import math

import torch


def _validate_inputs(
    input: torch.Tensor, weight: torch.Tensor, eps: float
) -> None:
    if input.ndim < 1 or input.shape[-1] == 0:
        raise ValueError("input must have a nonempty hidden dimension")
    if weight.ndim != 1 or weight.shape[0] != input.shape[-1]:
        raise ValueError("weight must have shape (hidden_size,)")
    if input.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        raise ValueError("input and weight must be BF16")
    if weight.device != input.device:
        raise ValueError("input and weight must share a device")
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")


def rmsnorm(
    input: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
    *,
    return_aux: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Normalize BF16 ``input[..., H]`` using BF16 ``weight[H]``.

    Compute ``input / sqrt(mean(input**2, dim=-1) + eps) * weight``
    entirely in FP64 and return FP64 without downcasting. The output preserves the
    input shape and device. Inputs are not modified. The selected device
    must support PyTorch FP64 operations; there is no precision fallback.
    With return_aux=True, also return FP64 rstd with shape input.shape[:-1].
    The default return arity stays one.
    """
    _validate_inputs(input, weight, eps)
    x = input.to(torch.float64)
    w = weight.to(torch.float64)
    inv_rms = (x.square().mean(dim=-1, keepdim=True) + eps).sqrt().reciprocal()
    normalized = x * inv_rms * w
    if return_aux:
        return normalized, inv_rms.squeeze(-1)
    return normalized


def rmsnorm_musa(
    input: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    """Use PyTorch MUSA FP32 operations on BF16 inputs; return FP32.

    Import torch_musa and place inputs on MUSA before calling. Shape,
    weight and epsilon semantics match rmsnorm. No input is modified or
    moved to CPU. FP32 arithmetic can differ from the FP64 golden.
    """
    _validate_inputs(input, weight, eps)
    if input.device.type != "musa":
        raise ValueError("input and weight must be on MUSA")
    x = input.to(torch.float32)
    w = weight.to(torch.float32)
    inv_rms = (x.square().mean(dim=-1, keepdim=True) + eps).sqrt().reciprocal()
    return x * inv_rms * w
