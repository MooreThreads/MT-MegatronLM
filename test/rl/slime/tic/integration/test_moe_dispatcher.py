"""TE permutation and Megatron AlltoAll postprocessing on MUSA."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from .checks import assert_bytes


@pytest.mark.parametrize("k", [7, 8])
def test_unpermute_topk_order_and_gradients(k):
    from transformer_engine.pytorch.permutation import moe_permute_with_probs
    from transformer_engine.pytorch.permutation import moe_unpermute

    tokens, experts, width = 5, 80 if k == 7 else 16, 64
    # HACK(@dinglei): for rl align
    # Different non-monotonic routes for each token, including unused experts.
    ids = (torch.arange(k, device="musa") * 5 + torch.arange(tokens, device="musa")[:, None]) % experts
    mask = torch.zeros((tokens, experts), dtype=torch.bool, device="musa").scatter_(1, ids, True)
    weights = torch.arange(tokens * experts, dtype=torch.float32, device="musa").reshape(tokens, experts) / 64
    weights.requires_grad_()
    x = torch.ones((tokens, width), dtype=torch.bfloat16, device="musa")
    _, _, row_map = moe_permute_with_probs(x, weights.detach(), mask, num_out_tokens=tokens * k)
    rows = torch.arange(tokens * k, device="musa").to(x.dtype)[:, None].expand(-1, width).contiguous()
    rows.requires_grad_()
    out = moe_unpermute(rows, row_map, merging_probs=weights, restore_shape=x.shape, topk_ids=ids)
    # Permuted rows are grouped by expert; compute the reference without reading TE's map.
    expert, token = mask.T.contiguous().nonzero(as_tuple=True)
    slots = torch.zeros_like(weights, dtype=torch.long)
    slots[token, expert] = torch.arange(tokens * k, device="musa")
    selected = rows.detach()[slots.gather(1, ids)].float()
    expected = (selected * weights.detach().gather(1, ids).unsqueeze(-1)).sum(1)
    # HACK END
    out.sum().backward()
    assert_bytes(out, expected.to(x.dtype))
    assert_bytes(rows.grad, weights.detach()[token, expert, None].to(x.dtype).expand_as(rows))
    expected_dw = torch.zeros_like(weights).scatter_(1, ids, selected.sum(-1))
    assert_bytes(weights.grad, expected_dw)


def test_top7_combine_rounding_regression():
    from transformer_engine.pytorch.permutation import moe_permute_with_probs
    from transformer_engine.pytorch.permutation import moe_unpermute

    # HACK(@dinglei): for rl align
    # One token/channel from the layer-2 mismatch. Separate FP32 mul/add gives
    # -1.8924474716186523e-06 after the final BF16 cast.
    ids = torch.tensor([[20, 0, 47, 34, 78, 46, 59]], device="musa")
    selected = torch.tensor(
        [
            [
                0.04749626666307449,
                0.043245844542980194,
                0.023512355983257294,
                0.022435646504163742,
                0.022435646504163742,
                0.022087816148996353,
                0.02174537442624569,
            ]
        ],
        dtype=torch.float32,
        device="musa",
    )
    probs = selected.new_zeros((1, 80)).scatter_(1, ids, selected)
    mask = probs.ne(0)
    inputs = torch.ones((1, 64), device="musa", dtype=torch.bfloat16)
    _, _, row_map = moe_permute_with_probs(inputs, probs, mask, num_out_tokens=7)
    values = inputs.new_tensor(
        [
            0.034912109375,
            -0.034423828125,
            0.0025177001953125,
            -0.0021514892578125,
            0.00860595703125,
            -0.019775390625,
            0.0028228759765625,
        ]
    )
    rows = values[ids[0].argsort(), None].expand(-1, 64).contiguous()
    output = moe_unpermute(rows, row_map, merging_probs=probs, restore_shape=inputs.shape, topk_ids=ids)
    assert_bytes(output, torch.full_like(inputs, -1.8998980522155762e-06))
    # HACK END


@pytest.mark.parametrize("k, experts", [(7, 80), (8, 128)])
@pytest.mark.parametrize("count", [0, 1152])
def test_permute_preserves_routing_weights_when_disabled(monkeypatch, k, experts, count):
    from transformer_engine.pytorch.permutation import moe_permute_with_probs

    monkeypatch.setenv("USE_RL_ALIGNED_MOE", "0")
    generator = torch.Generator().manual_seed(21)
    ids = torch.rand(count, experts, generator=generator).topk(k).indices
    mask = torch.zeros(count, experts, dtype=torch.bool).scatter_(1, ids, True)
    expert, token = mask.T.nonzero(as_tuple=True)
    x = torch.randn(count, 64, dtype=torch.bfloat16, generator=generator)
    probs = torch.rand(count, experts, generator=generator)
    inputs = x.musa().requires_grad_()
    weights = probs.musa().requires_grad_()
    routing_map = mask.musa()
    output, routed, mapping = moe_permute_with_probs(inputs, weights, routing_map, count * k)
    rows = mapping[:, :k].cpu().long()
    assert_bytes(rows.flatten().sort().values, torch.arange(count * k))
    assert_bytes(expert[rows], ids.sort(descending=True).values)
    assert_bytes(token[rows], torch.arange(count)[:, None].expand_as(rows))
    assert_bytes(output.cpu(), x[token])
    assert_bytes(routed.cpu(), probs[token, expert])
    (output.sum() + routed.sum()).backward()
    assert_bytes(inputs.grad.cpu(), torch.full_like(x, k))
    assert_bytes(weights.grad.cpu(), mask.float())


@pytest.fixture(params=[(7, 80), (8, 128)], ids=["top7", "top8"])
def routes(request):
    k, experts = request.param
    return (torch.arange(k, device="musa") * 23 % experts), experts


@pytest.mark.parametrize("tokens", [0, 3])
def test_permute_returns_unit_weights_when_aligned(routes, tokens):
    from transformer_engine.pytorch.permutation import moe_permute_with_probs

    ids, experts = routes
    mask = torch.zeros((tokens, experts), device="musa", dtype=torch.bool).scatter_(
        1, ids.expand(tokens, -1), True
    )
    probs = (mask.float() / experts).requires_grad_()
    inputs = torch.randn(tokens, 64, device="musa", dtype=torch.bfloat16, requires_grad=True)
    rows, weights, mapping = moe_permute_with_probs(inputs, probs, mask, tokens * ids.numel())
    assert not weights.requires_grad
    assert_bytes(weights, probs.new_ones(tokens * ids.numel()))
    assert_bytes(rows, inputs.repeat(ids.numel(), 1))
    assert mapping.size(0) == tokens
    rows.sum().backward()
    assert probs.grad is None
    assert_bytes(inputs.grad, torch.full_like(inputs, ids.numel()))


def test_combine_requires_topk_ids(monkeypatch):
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
    from transformer_engine.pytorch import permutation

    dispatcher = object.__new__(MoEAlltoAllTokenDispatcher)
    dispatcher.routing_map = torch.ones(1, 80, device="musa", dtype=torch.bool)
    dispatcher.probs = dispatcher.routing_map.float()
    dispatcher.hidden_shape_before_permute = (1, 64)
    dispatcher.reversed_local_input_permutation_mapping = None
    unpermute = Mock()
    monkeypatch.setattr(permutation, "moe_unpermute", unpermute)
    with pytest.raises(AttributeError, match="_topk_order_expert_ids"):
        dispatcher.combine_postprocess(torch.ones(7, 64, device="musa"))
    unpermute.assert_not_called()


@pytest.mark.parametrize("tokens", [0, 3])
def test_moe_postprocess_shared_expert_scaling(monkeypatch, routes, tokens):
    from megatron.core.transformer.moe import moe_layer
    from transformer_engine.pytorch import permutation

    ids, experts = routes
    k = ids.numel()
    scale = 2.643 if k == 7 else None
    config = SimpleNamespace(moe_router_topk_scaling_factor=scale, moe_latent_size=None)
    dispatcher = object.__new__(moe_layer.MoEAlltoAllTokenDispatcher)
    layer = SimpleNamespace(config=config, token_dispatcher=dispatcher)
    x = torch.ones((tokens, 64), device="musa", dtype=torch.bfloat16)
    ids = ids.expand(tokens, -1)
    mask = torch.zeros((tokens, experts), device="musa", dtype=torch.bool).scatter_(1, ids, True)
    mask._topk_order_expert_ids = ids
    probs = (mask.float() / (experts if k == 7 else k)).requires_grad_()
    rows, _, row_map = permutation.moe_permute_with_probs(x, probs, mask, tokens * k)
    rows.requires_grad_()
    dispatcher.hidden_shape_before_permute = dispatcher.hidden_shape = x.shape
    dispatcher.routing_map = mask
    dispatcher.probs = probs
    dispatcher.reversed_local_input_permutation_mapping = row_map
    shared = x.clone().requires_grad_() if k == 7 else None
    unpermute = Mock(wraps=permutation.moe_unpermute)
    monkeypatch.setattr(permutation, "moe_unpermute", unpermute)
    out = moe_layer.MoELayer.postprocess(layer, rows, shared)
    unpermute.assert_called_once()
    assert dispatcher.probs is None and dispatcher.routing_map is None
    expected = torch.add(x, torch.full_like(x, 7 / 80), alpha=2.643) if k == 7 else x
    assert_bytes(out, expected)
    out.sum().backward()
    assert rows.grad.shape == rows.shape
    if tokens:
        routed_grad = torch.full_like(x, 2.643 if k == 7 else 1.0)
        expected_rows = (routed_grad[:, :1].float() / (experts if k == 7 else k)).to(x.dtype)
        assert_bytes(rows.grad, expected_rows.repeat(k, 64))
        assert_bytes(probs.grad, mask.float() * routed_grad.float().sum(-1, keepdim=True))
        if k == 7:
            assert_bytes(shared.grad, x)
