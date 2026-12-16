"""Router choices and gradients for pre-softmax and renormalized TopK."""

import torch

from .checks import assert_bytes


def test_top7_pre_softmax_gradients():
    from transformer_engine.pytorch.router import fused_topk_with_score_function

    logits = torch.linspace(-2, 2, 80, device="musa").to(torch.bfloat16).repeat(4, 1).requires_grad_()
    probs, routing_map = fused_topk_with_score_function(
        logits,
        7,
        True,
        None,
        None,
        2.643,
        "softmax",
        None,
    )
    ids = routing_map._topk_order_expert_ids
    weights = probs.gather(1, ids)
    upstream = torch.arange(1, 8, device="musa", dtype=torch.float32).expand_as(weights)
    weights.backward(upstream)
    ref_logits = logits.detach().float().requires_grad_()
    ref_weights = ref_logits.softmax(-1).gather(1, ids.long())
    ref_weights.backward(upstream)
    torch.testing.assert_close(weights, ref_weights, rtol=1e-5, atol=1e-7)
    assert_bytes(logits.grad, ref_logits.grad.to(logits.dtype))


def test_top8_renormalized_gradients_with_ties():
    from rl_engine.backends.musa.moe.topk import route_topk
    from transformer_engine.pytorch.router import fused_topk_with_score_function

    # HACK(@dinglei): for rl align
    # Ties make it unsafe to reconstruct slots with a second topk.
    logits = torch.arange(128, device="musa").remainder(13).bfloat16().repeat(4, 1).requires_grad_()
    expected, ids = route_topk(logits.detach(), 8, renormalize=True)
    # HACK END
    probs, routing_map = fused_topk_with_score_function(
        logits,
        8,
        False,
        None,
        None,
        None,
        "softmax",
        None,
    )
    indices = routing_map._topk_order_expert_ids
    w = probs.gather(1, indices)
    assert_bytes(indices, ids.long())
    assert_bytes(w, expected)
    g = torch.randn_like(w)
    ref = logits.float().gather(1, indices).softmax(-1)
    torch.testing.assert_close(
        torch.autograd.grad(w, logits, g)[0], torch.autograd.grad(ref, logits, g)[0], atol=1e-5, rtol=0.008
    )


def test_router_supports_top7_and_top8():
    from megatron.core.transformer.moe import router
    from rl_engine.backends.musa.moe.topk import route_topk

    for k, n in [(8, 128), (7, 80), (8, 128)]:
        logits = (torch.arange(5 * n, device="musa").reshape(5, n) * 17 % 37) / 16
        logits = logits.to(torch.bfloat16).requires_grad_()
        kw = dict(use_pre_softmax=k == 7, scaling_factor=2.643 if k == 7 else None)
        weights, ids = route_topk(logits.detach(), k, renormalize=k == 8)
        probs, mask = router.topk_routing_with_score_function(logits, k, fused=True, **kw)
        assert_bytes(mask._topk_order_expert_ids, ids.long())
        assert_bytes(probs.gather(1, ids.long()), weights)
        upstream = torch.arange(1, k + 1, device="musa", dtype=torch.float32).expand_as(weights)
        probs.gather(1, ids.long()).backward(upstream)
        assert logits.grad.isfinite().all() and logits.grad.count_nonzero()
        if k == 8:
            ref = logits.detach().float().requires_grad_()
            ref.gather(1, ids.long()).softmax(-1).backward(upstream)
            torch.testing.assert_close(logits.grad, ref.grad.to(logits.dtype), atol=1e-5, rtol=0.008)
