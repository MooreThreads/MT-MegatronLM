import pytest
import torch
from sglang.srt.hardware_backend.musa.jit_kernel import rotary_embedding

from kernels.aligned.rope.mla_rope import interleaved_rope


def bits(a, b):
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


@pytest.mark.parametrize('heads,width', [(32, 192), (1, 576)])
@pytest.mark.parametrize('tokens', [1, 17, 513])
def test_interleaved_rope(heads, width, tokens):
    torch.manual_seed(21)
    options = dict(device='musa', dtype=torch.bfloat16)
    x = torch.randn(tokens, heads, width, **options)[..., -64:].detach().requires_grad_()
    positions = torch.arange(tokens, device='musa') % 257
    angles = torch.randn(257, 32, device='musa')
    cache = torch.cat((angles.cos(), angles.sin()), -1).bfloat16()
    ref = x.detach().contiguous().clone()
    rotary_embedding(positions, ref, None, 64, cache, False)
    y = interleaved_rope(x, positions, cache)
    bits(y, ref)
    grad = torch.randn_like(y)
    dx, = torch.autograd.grad(y, x, grad)
    cos, sin = cache[positions, None].float().chunk(2, dim=-1)
    even, odd = grad.float()[..., ::2], grad.float()[..., 1::2]
    bits(dx, torch.stack((even*cos + odd*sin, odd*cos - even*sin), -1).flatten(-2).bfloat16())
    # Reorder, duplicate, and pad the last token, then run a smaller batch.
    ids = torch.arange(tokens - 1, -1, -2, device='musa')
    ids = torch.cat((ids, ids[-1:]))
    sub = x.detach()[ids].requires_grad_()
    small = interleaved_rope(sub, positions[ids], cache)
    bits(small, y[ids])
    bits(torch.autograd.grad(small, sub, grad[ids])[0], dx[ids])
    bits(interleaved_rope(x[:0], positions[:0], cache), y[:0])


def test_decode_graph_replay():
    positions = torch.arange(8, device='musa')
    cache = torch.randn(32, 64, device='musa', dtype=torch.bfloat16)
    x = torch.randn(8, 32, 192, device='musa', dtype=cache.dtype)[..., 128:]
    interleaved_rope(x, positions, cache)
    torch.musa.synchronize()
    graph = torch.musa.MUSAGraph()
    with torch.musa.graph(graph):
        out = interleaved_rope(x, positions, cache)
    positions.add_(7)
    graph.replay()
    ref = x.contiguous().clone()
    rotary_embedding(positions, ref, None, 64, cache, False)
    bits(out, ref)
