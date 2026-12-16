"""CPU FP64 Neox RoPE 数学参考；不复用任何被测实现或量化后的 cache。"""

import math

import torch


def cos_sin(positions, rotary_dim=128, rotary_base=10_000_000):
    """返回给定位置的 FP64 cos/sin，各为 [T, rotary_dim/2]，始终位于 CPU。"""
    if positions.device.type != "cpu":
        raise ValueError("golden positions must be on CPU")
    if positions.ndim != 1 or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("positions must be 1D int32 or int64")
    if positions.numel() == 0 or (positions < 0).any():
        raise ValueError("positions must be nonempty and nonnegative")
    if rotary_dim <= 0 or rotary_dim % 2:
        raise ValueError("rotary_dim must be positive and even")
    if not math.isfinite(rotary_base) or rotary_base <= 0:
        raise ValueError("rotary_base must be finite and positive")
    exponent = torch.arange(0, rotary_dim, 2, dtype=torch.float64, device="cpu") / rotary_dim
    inverse = 1.0 / (rotary_base ** exponent)
    angles = positions.to(torch.float64)[:, None] * inverse[None, :]
    return angles.cos(), angles.sin()


def rope(positions, query, key, rotary_base=10_000_000, *, return_aux=False):
    """对 CPU BF16 [T,H,D] Q/K 做全维 Neox 旋转，返回 CPU FP64 Q/K。

    Q/K 可以有不同的 head 数，但 T、D 必须相同，D 为正偶数。
    return_aux=True 时额外返回实际参与参考旋转的 FP64 cos、sin；
    所有中间值与输出均不降精度。positions 显式表示 packed 序列的位置重置。
    """
    for tensor in (query, key):
        if tensor.device.type != "cpu" or tensor.dtype != torch.bfloat16:
            raise ValueError("golden query/key must be CPU BF16")
        if tensor.ndim != 3 or tensor.shape[0] != positions.numel() or tensor.numel() == 0:
            raise ValueError("query/key must have nonempty shape [T,H,D]")
    if query.shape[-1] != key.shape[-1]:
        raise ValueError("query/key head dimensions must match")
    cos, sin = cos_sin(positions, query.shape[-1], rotary_base)
    outputs = []
    for tensor in (query, key):
        first, second = tensor.to(torch.float64).chunk(2, dim=-1)
        outputs.append(torch.cat((
            first * cos[:, None, :] - second * sin[:, None, :],
            second * cos[:, None, :] + first * sin[:, None, :],
        ), dim=-1))
    return (*outputs, cos, sin) if return_aux else tuple(outputs)
