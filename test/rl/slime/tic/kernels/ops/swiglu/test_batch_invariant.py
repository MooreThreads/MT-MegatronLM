import pytest
import torch

from kernels.aligned.swiglu.swiglu import silu_and_mul_masked_fwd
from kernels.goldens.swiglu.swiglu import swiglu as golden


def run(x, counts):
    output = torch.full((*x.shape[:2], x.shape[-1] // 2), 17., device=x.device, dtype=x.dtype)
    silu_and_mul_masked_fwd(x, output, counts)
    return output


def same(actual, expected):
    assert actual.shape == expected.shape
    assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))


def test_expert_row_order_padding_and_splits():
    torch.manual_seed(45)
    x = torch.randn(16, 19, 1536, device='musa', dtype=torch.bfloat16)
    counts = torch.tensor([0, 1, 2, 3, 18, 19, 8, 0] * 2, dtype=torch.int32, device=x.device)
    base = run(x, counts)
    same(run(x, counts), base)
    order = torch.randperm(16, device=x.device)
    same(run(x[order], counts[order]), base[order])
    # Keep the valid prefix of each expert while reversing its row order.
    col = torch.arange(19, device=x.device)[None, :]
    order = torch.where(col < counts[:, None], counts[:, None] - 1 - col, col)
    expert = torch.arange(16, device=x.device)[:, None]
    same(run(x[expert, order], counts), base[expert, order])
    # Cross the native kernel's scalar/vector threshold and its capacity specialization.
    for first in range(0, 19, 2):
        same(run(x[:, first:first+2].contiguous(), (counts-first).clamp(0, 2)), base[:, first:first+2])
    padded = torch.zeros(16, 8192, 1536, device=x.device, dtype=x.dtype)
    padded[:, :19] = x
    result = run(padded, counts)
    same(result[:, :19], base)
    assert (result[:, 19:] == 17.).all()


@pytest.mark.parametrize(('width', 'mask_dtype'), [(769, torch.int32), (768, torch.int64)])
def test_fallback(width, mask_dtype):
    torch.manual_seed(46)
    x = torch.randn(3, 4, 2*width, device='musa', dtype=torch.bfloat16)
    counts = torch.tensor([0, 1, 4], device=x.device, dtype=mask_dtype)
    out = run(x, counts)
    for i, n in enumerate([0, 1, 4]):
        if n:
            torch.testing.assert_close(out[i, :n].cpu().double(), golden(x[i, :n].cpu()),
                                       rtol=.0041, atol=.0001)
        assert (out[i, n:] == 17.).all()
