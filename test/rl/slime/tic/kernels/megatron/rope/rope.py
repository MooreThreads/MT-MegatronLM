# Copyright (c) 2023-2024, NVIDIA CORPORATION. All rights reserved.
"""Megatron CP=1、非融合、Neox RoPE 的独立提取。

来源：/home/dist/projects/RL/qwen3/Megatron-LM/megatron/core/models/common/
embeddings/{rotary_pos_embedding.py,rope_utils.py}。
固定 mscale=1、全维旋转、无 scaling；MUSA FP32 生成频率与 sin/cos。
上游在 apply 时计算 sin/cos；这里提前转换并打包为 [cos,sin] 以统一测试接口。
这只是 cache 布局适配，旋转保留 eager BF16 两次乘法和加法各自的舍入。
不导入 Megatron 框架，不安装训练工程的 monkey patch。
"""

import torch


def build_cos_sin_cache(
    max_position_embeddings=262400, rotary_dim=128, rotary_base=10_000_000,
    dtype=torch.bfloat16, device="musa",
):
    """按原生 full-frequency 布局计算，再取半维打包；调用方注册 torch_musa。"""
    device = torch.device(device)
    if device.type != "musa":
        raise ValueError("Megatron cache must be generated on MUSA")
    inverse = 1.0 / (
        rotary_base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=device)
                        / rotary_dim)
    )
    seq = torch.arange(max_position_embeddings, dtype=torch.float32, device=device) + 0
    half = torch.outer(seq, inverse)
    freqs = torch.cat((half, half), dim=-1)[:, None, None, :]
    cos = (torch.cos(freqs) * 1.0).to(dtype)[:, 0, 0, :rotary_dim // 2]
    sin = (torch.sin(freqs) * 1.0).to(dtype)[:, 0, 0, :rotary_dim // 2]
    return torch.cat((cos, sin), dim=-1)


def _rotate_half(x):
    first, second = torch.chunk(x, 2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def rope_forward(positions, query, key, cache):
    """适配 [T,H,128] Q/K 和显式 positions；保留原生 eager 运算顺序。"""
    cos, sin = cache.index_select(0, positions).chunk(2, dim=-1)
    cos = torch.cat((cos, cos), dim=-1)[:, None, :]
    sin = torch.cat((sin, sin), dim=-1)[:, None, :]
    return tuple((x * cos.to(x.dtype)) + (_rotate_half(x) * sin.to(x.dtype))
                 for x in (query, key))
