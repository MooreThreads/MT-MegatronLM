"""GEMM accuracy, golden self-checks and interface contracts."""

import math

import pytest
import torch

from kernels.ops.accuracy import assert_aligned_accuracy
from kernels.goldens.gemm.gemm import gemm, gemm_musa
from kernels.goldens.gemm.gemm import gemm as golden

PROJECTIONS = [
    pytest.param(2048, 5120, id="qkv"),
    pytest.param(4096, 2048, id="o_proj"),
    pytest.param(2048, 128, id="router"),
    pytest.param(2048, 1536, id="expert_gate_up"),
    pytest.param(768, 2048, id="expert_down"),
    pytest.param(2048, 151936, id="lm_head"),
]


def make_inputs(m, k, n, seed=0):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn(m, k, generator=gen).mul_(0.1).bfloat16()
    b = torch.randn(n, k, generator=gen).mul_(0.1).bfloat16().t()
    return a, b


@pytest.mark.parametrize("m", [9, 33, 257, 1023])
@pytest.mark.parametrize("k,n", PROJECTIONS)
def test_accuracy_random(accuracy_impls, gemm_device, record_property, assert_bytes, m, k, n):
    a, b = make_inputs(m, k, n)
    expected = golden(a, b)
    assert expected.dtype == torch.float64 and expected.device.type == "cpu"
    assert torch.isfinite(expected).all()
    device_a, device_b = a.to(gemm_device), b.to(gemm_device)
    assert device_a.stride() == a.stride() and device_b.stride() == b.stride()

    def compare(implementation, forward):
        with torch.no_grad():
            actual = forward(device_a, device_b)
        context = f"{implementation}, random, A={tuple(a.shape)}, B={tuple(b.shape)}, nt"
        assert actual.shape == expected.shape, context
        assert actual.dtype == torch.bfloat16 and actual.device == gemm_device, context
        value = actual.cpu().double()
        assert torch.isfinite(value).all(), context
        assert_bytes(device_a, a, context + ", A unchanged")
        assert_bytes(device_b, b, context + ", B unchanged")
        diff = (value - expected).abs()
        mean_diff, max_diff = diff.mean().item(), diff.max().item()
        record_property("gemm_error", {
            "case": "random", "implementation": implementation,
            "m": a.shape[0], "k": a.shape[1], "n": b.shape[1], "layout": "nt",
            "dtype": str(actual.dtype), "seed": 0, "elements": diff.numel(),
            "mean_abs_diff": mean_diff, "max_abs_diff": max_diff,
        })
        return mean_diff, max_diff

    errors = {name: compare(name, forward) for name, forward in accuracy_impls}
    assert_aligned_accuracy(f"gemm random {m=}, {k=}, {n=}, nt", "output", errors)


@pytest.mark.parametrize("layout", ["nn", "nt"])
def test_golden_against_scalar_sum(layout):
    gen = torch.Generator(device="cpu").manual_seed(17)
    a = torch.randn(3, 17, generator=gen).bfloat16()
    b = torch.randn(5, 17, generator=gen).bfloat16().t()
    if layout == "nn":
        b = b.contiguous()
    before = (a.clone(), b.clone())
    actual = gemm(a, b)
    expected = torch.tensor([
        [math.fsum(a[i, k].item() * b[k, j].item() for k in range(17))
         for j in range(5)] for i in range(3)
    ], dtype=torch.float64)
    assert actual.dtype == torch.float64 and actual.device.type == "cpu"
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert not torch.equal(actual, actual.bfloat16().double())
    for value, saved in zip((a, b), before):
        torch.testing.assert_close(value, saved, atol=0, rtol=0)


def test_golden_cancellation_preserves_small_term():
    # A FP32 reduction can lose the middle term; FP64 must retain it.
    a = torch.tensor([[2**30, 1, -(2**30)]], dtype=torch.bfloat16)
    b = torch.ones(3, 1, dtype=torch.bfloat16)
    assert gemm(a, b).item() == 1.0


@pytest.mark.parametrize("invalid", ["rank_a", "rank_b", "k", "empty", "dtype_a", "dtype_b"])
def test_golden_invalid_inputs(invalid):
    a = torch.ones(2, 3, dtype=torch.bfloat16)
    b = torch.ones(3, 4, dtype=torch.bfloat16)
    if invalid == "rank_a":
        a = a.unsqueeze(0)
    elif invalid == "rank_b":
        b = b.unsqueeze(0)
    elif invalid == "k":
        b = b[:2]
    elif invalid == "empty":
        a = a[:0]
    elif invalid == "dtype_a":
        a = a.float()
    else:
        b = b.float()
    with pytest.raises(ValueError):
        gemm(a, b)


def test_musa_reference_rejects_cpu():
    with pytest.raises(ValueError, match="on MUSA"):
        gemm_musa(torch.ones(2, 3, dtype=torch.bfloat16),
                  torch.ones(3, 4, dtype=torch.bfloat16))
