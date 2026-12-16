import pytest
import torch
import torch_musa  # register MUSA

from rl_engine.backends.musa.moe.topk import route_topk, route_topk_with_aux
from kernels.goldens.topk.topk import topk as golden_topk
from kernels.ops.accuracy import assert_aligned_accuracy
from kernels.sglang.topk.topk import topk as sglang_topk


def identical(a, b):
    assert a.dtype == b.dtype and a.shape == b.shape
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _top7(x, save_full_probs=False):
    return route_topk_with_aux(
        x,
        7,
        pre_softmax=True,
        renormalize=False,
        save_full_probs=save_full_probs,
    )


@pytest.mark.parametrize("k, experts", [(7, 80), (8, 128)])
def test_route_topk_matches_kernel(topk_op, musa, k, experts):
    logits = torch.randn((33, experts), generator=torch.Generator().manual_seed(21)).bfloat16().to(musa)
    weights, ids = route_topk(logits, k, pre_softmax=k == 7, renormalize=k == 8)
    expected_weights, expected_ids = topk_op(logits, k)
    identical(weights, expected_weights)
    identical(ids, expected_ids)


@pytest.mark.parametrize('rows', [0, 1, 31, 33, 4096, 16384])
def test_route_topk_top7_reference(rows, record_property):
    torch.manual_seed(21)
    x = torch.randn(rows, 80).bfloat16().to('musa')
    if rows:
        x[0].zero_()
    if rows > 1:
        x[1, ::2] = -0.0
        x[1, 1::2] = 0.0
        x[2].mul_(100)
    reference = sglang_topk(x, 7)
    w, i, probs = _top7(x, save_full_probs=True)
    wi, ii = route_topk(x, 7, pre_softmax=True, renormalize=False)
    identical(w, reference[0])
    identical(i, reference[1])
    identical(wi, w)
    identical(ii, i)
    identical(probs.gather(1, i.long()), w)
    ref_w, _, ref_probs = golden_topk(x.cpu(), 7, save_full_probs=True)
    torch.testing.assert_close(probs.cpu().double(), ref_probs, rtol=2e-6, atol=1e-37)
    if rows:
        errors = {}
        for name, weights in (("aligned", w), ("sglang", reference[0])):
            diff = (weights.cpu().double() - ref_w).abs()
            errors[name] = (diff.mean().item(), diff.max().item())
        assert_aligned_accuracy(f"route_topk T={rows}, K=7", "weights", errors)
        diff = (probs.cpu().double() - ref_probs).abs()
        record_property('topk_error', {
            'case': f'top7 ({rows}, 80)',
            'output': 'probs',
            'implementation': 'aligned',
            'input_shape': (rows, 80),
            'mean_abs_diff': diff.mean().item(),
            'max_abs_diff': diff.max().item(),
        })


def test_route_topk_top7_row_invariance():
    torch.manual_seed(77)
    x = torch.randn(193, 80).bfloat16().to('musa')
    order = torch.randperm(len(x)).to(x.device)
    for actual, expected in zip(_top7(x[order], True), _top7(x, True)):
        identical(actual, expected[order])
    for actual, expected in zip(_top7(x[7:24], True), _top7(x, True)):
        identical(actual, expected[7:24])


@pytest.mark.parametrize('rows', [0, 32, 259])
def test_route_topk_top7_forward_only_contract(rows):
    torch.manual_seed(23)
    x = torch.randn(rows, 80).bfloat16().to('musa').requires_grad_()
    with pytest.raises(RuntimeError, match="forward-only"):
        route_topk(x, 7, pre_softmax=True, renormalize=False)


@pytest.mark.parametrize('scale', [0.125, 4, 16, 64, 256])
def test_route_topk_top7_extreme_logits_and_offset(scale):
    rows = 4096
    storage = (scale * torch.randn(80 * rows + 1)).bfloat16().to('musa')
    x = storage[1:].view(rows, 80)
    x[0] = torch.arange(80, dtype=torch.int16).view(torch.bfloat16).to('musa')
    w, i, p = _top7(x, save_full_probs=True)
    expected = sglang_topk(x, 7)
    wi, ii = route_topk(x, 7, pre_softmax=True, renormalize=False)
    identical(wi, expected[0])
    identical(ii, expected[1])
    identical(w, expected[0])
    identical(i, expected[1])
    identical(w, p.gather(1, i.long()))
    aligned = x.clone()
    wi, ii = route_topk(aligned, 7, pre_softmax=True, renormalize=False)
    identical(wi, expected[0])
    identical(ii, expected[1])
