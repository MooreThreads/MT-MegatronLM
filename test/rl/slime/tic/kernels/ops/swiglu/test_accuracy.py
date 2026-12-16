import math

import pytest
import torch
from megatron.core.fusions.fused_bias_swiglu import weighted_bias_swiglu_impl

from kernels.ops.accuracy import assert_aligned_accuracy
from kernels.aligned.swiglu.swiglu import silu_and_mul_masked_fwd as aligned
from kernels.goldens.swiglu.swiglu import swiglu as golden
from kernels.megatron.swiglu.swiglu import weighted_swiglu
from kernels.sglang.swiglu.swiglu import silu_and_mul_masked_fwd as sglang_masked, swiglu


def test_golden():
    x = torch.tensor([[0., 1., 3., -2.]], dtype=torch.bfloat16)
    expected = torch.tensor([[0., -1. / (1. + math.exp(-1.))]], dtype=torch.float64)
    torch.testing.assert_close(golden(x, torch.tensor([[0.5]])), expected)


def test_weighted_extraction():
    torch.manual_seed(42)
    x = torch.randn(32, 1536, device='musa', dtype=torch.bfloat16)
    w = torch.linspace(-1, 2, 32, device='musa', dtype=torch.float32)[:, None]
    got = weighted_swiglu(x, w)
    expected = weighted_bias_swiglu_impl(x, None, w)
    assert torch.equal(got.view(torch.uint8), expected.view(torch.uint8))
    torch.testing.assert_close(got.cpu().double(), golden(x.cpu(), w.cpu()), rtol=.012, atol=.001)


@pytest.mark.parametrize('rows', [8, 32, 512, 1024, 4096, 131072])
def test_accuracy_random(rows, record_property):
    torch.manual_seed(42)
    counts = [rows // 16 + int(i < rows % 16) for i in range(16)]
    cap = max(counts) + int(rows != 131072)
    x = torch.randn(16, cap, 1536, dtype=torch.bfloat16, device='musa')
    mask = torch.tensor(counts, dtype=torch.int32, device='musa')
    valid = torch.arange(cap, device='musa')[None, :] < mask[:, None]
    packed = x[valid]
    w = torch.ones(rows, 1, device='musa', dtype=x.dtype)
    outputs = {'megatron': weighted_swiglu(packed, w), 'sglang_packed': swiglu(packed)}
    for name, fn in [('sglang_masked', sglang_masked), ('aligned', aligned)]:
        out = torch.full((16, cap, 768), 23., device='musa', dtype=x.dtype)
        fn(x, out, mask)
        assert torch.all(out[~valid] == 23.)
        outputs[name] = out[valid]
    sums = dict.fromkeys(outputs, 0.)
    maxima = dict.fromkeys(outputs, 0.)
    for start in range(0, rows, 1024):
        chunk = slice(start, start + 1024)
        ref = golden(packed[chunk].cpu())
        for name, out in outputs.items():
            assert out.dtype == torch.bfloat16 and out.shape == (rows, 768)
            value = out[chunk].cpu().double()
            errors = (value - ref).abs()
            sums[name] += errors.sum().item()
            maxima[name] = max(maxima[name], errors.max().item())
    metrics = {}
    for name in outputs:
        metrics[name] = (sums[name] / (rows * 768), maxima[name])
        record_property('swiglu_error', (rows, name, *metrics[name]))
    assert_aligned_accuracy(f"swiglu M={rows}", "output", metrics)
