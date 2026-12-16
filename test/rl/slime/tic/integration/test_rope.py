"""Packed RoPE layout, cache lifetime and gradients through Megatron."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from .checks import assert_bytes


@pytest.mark.parametrize("heads", [1, 5])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_packed_neox_forward_and_backward(heads, dtype):
    from megatron.core.models.common.embeddings import rope_utils

    pos = torch.tensor([0, 1, 2, 0, 1], device="musa")
    cu = torch.tensor([0, 3, 5], dtype=torch.int32, device="musa")
    angles = torch.randn(3, 64, device="musa")
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).to(dtype)
    x = torch.randn(5, heads, 144, device="musa", dtype=table.dtype)[..., :128].requires_grad_()
    a, b = x.float().chunk(2, -1)
    c, s = table[pos, None].float().chunk(2, -1)
    ref = torch.cat((a * c - b * s, a * s + b * c), -1).to(x.dtype)
    actual = rope_utils.apply_rotary_pos_emb(x, table, SimpleNamespace(), cu_seqlens=cu)
    grad = torch.randn_like(actual)
    assert_bytes(actual, ref)
    assert_bytes(torch.autograd.grad(actual, x, grad)[0], torch.autograd.grad(ref, x, grad)[0])


@pytest.fixture(params=[64, 128])
def rotary_embedding(request):
    from megatron.core.models.common.embeddings.rotary_pos_embedding import RotaryEmbedding

    return RotaryEmbedding(request.param, 1.0, rotary_base=10000)


def test_rotary_embedding_cache(rotary_embedding):
    rope = rotary_embedding
    with torch.inference_mode():
        table = rope(3, offset=5, packed_seq=True)
    assert table is rope(3, offset=5, packed_seq=True)
    assert not table.is_inference()
    assert_bytes(rope(3, offset=5), table)
    assert_bytes(table, torch.cat(rope.get_cos_sin(3, offset=5), dim=-1).bfloat16())


def test_rotary_embedding_switch(rotary_embedding, monkeypatch):
    rope = rotary_embedding
    table = rope(3, offset=5, packed_seq=True)
    monkeypatch.setenv("USE_RL_ALIGNED_ATTENTION", "0")
    assert_bytes(rope(3, offset=5, packed_seq=True), rope.get_emb(3, offset=5))
    monkeypatch.setenv("USE_RL_ALIGNED_ATTENTION", "1")
    assert table is rope(3, offset=5, packed_seq=True)


def test_packed_neox_uses_cached_offset_and_preserves_tail(rotary_embedding):
    from megatron.core.models.common.embeddings import rope_utils
    from rl_engine.backends.musa.rope import neox

    freqs = rotary_embedding.get_emb(3, offset=5)
    table = rotary_embedding(3, offset=5, packed_seq=True)
    dim = table.size(-1)
    positions = torch.tensor([0, 1, 2, 0, 1], device=freqs.device)
    cu = torch.tensor([0, 3, 5], device=freqs.device, dtype=torch.int32)
    x = torch.ones(5, 1, dim + 8, device=freqs.device, dtype=torch.bfloat16)
    x[..., dim // 2 : dim] = 0
    angles = freqs[positions, 0, :, : dim // 2]
    expected = torch.cat((angles.cos().to(x), angles.sin().to(x), x[..., dim:]), dim=-1)
    with patch.object(neox, "neox_rope", wraps=neox.neox_rope) as kernel:
        actual = rope_utils.apply_rotary_pos_emb(x, table, SimpleNamespace(), cu_seqlens=cu)
    assert kernel.call_count == 1
    assert_bytes(actual, expected)


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("heads", [1, 4])
def test_packed_rope_ignores_cp_group(interleaved, heads):
    from megatron.core.models.common.embeddings import rope_utils

    dim = 64 if interleaved else 128
    cu = torch.tensor([0, 3, 5, 12], dtype=torch.int32, device="musa")
    angles = torch.randn(7, dim // 2, device="musa")
    table = torch.cat((angles.cos(), angles.sin()), dim=-1).bfloat16()
    x = torch.randn(12, heads, dim, device="musa", dtype=torch.bfloat16, requires_grad=True)
    kwargs = dict(cu_seqlens=cu, mla_rotary_interleaved=interleaved)
    with torch.inference_mode():
        ref = rope_utils.apply_rotary_pos_emb(x, table, SimpleNamespace(), **kwargs)
    cp = Mock()
    config = SimpleNamespace()
    out = rope_utils.apply_rotary_pos_emb(x, table, config, cp_group=cp, **kwargs)
    cp.size.assert_not_called()
    grad = torch.randn_like(out)
    dx = torch.autograd.grad(out, x, grad)[0]
    reference = rope_utils.apply_rotary_pos_emb(x, table.clone(), SimpleNamespace(), **kwargs)
    expected = torch.autograd.grad(reference, x, grad)[0]
    assert dx.isfinite().all() and dx.count_nonzero()
    assert_bytes(out, ref)
    assert_bytes(dx, expected)
