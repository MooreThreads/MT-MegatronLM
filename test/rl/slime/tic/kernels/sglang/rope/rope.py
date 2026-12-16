# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""SGLang Neox cache and MUSA forward, aligned to 021-32B sglang (b659096f8c).

Source: sglang/python/sglang/srt/layers/rotary_embedding/base.py::RotaryEmbedding
        (_compute_cos_sin_cache / forward_musa -> forward_cuda -> fallback_rotary_embedding)
        -> sglang.srt.hardware_backend.musa.jit_kernel.rotary_embedding
"""

import torch
from sglang.srt.hardware_backend.musa.jit_kernel import rotary_embedding as sgl_rotary_embedding


def build_cos_sin_cache(
    max_position_embeddings=262400, rotary_dim=128, rotary_base=10_000_000,
    dtype=torch.bfloat16, device="musa",
):
    """CPU FP32 pow/einsum/cos/sin -> dtype conversion -> MUSA."""
    device = torch.device(device)
    if device.type != "musa":
        raise ValueError("SGLang execution device must be MUSA")
    inverse = 1.0 / (
        rotary_base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device="cpu")
                        / rotary_dim)
    )
    seq = torch.arange(max_position_embeddings, dtype=torch.float32, device="cpu")
    freqs = torch.einsum("i,j -> ij", seq, inverse)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dtype).to(device)


def rope_forward(positions, query, key, cache):
    """SGLang MUSA JIT rotary_embedding on [T, H, head_size] Q/K (non-inplace copy for callers)."""
    positions = positions.flatten().contiguous()
    q = query.clone().contiguous()
    k = key.clone().contiguous()
    head_size = q.shape[-1]
    sgl_rotary_embedding(positions, q, k, head_size, cache.to(q.device, dtype=q.dtype), True)
    return q, k
