"""TE training normalization and fused residual inference."""

from unittest.mock import patch

import torch

from .checks import assert_bytes


def test_te_rmsnorm_matches_fused_add_rmsnorm():
    from rl_engine.backends.musa import norm
    from transformer_engine.pytorch.ops import RMSNorm

    layer = RMSNorm(2048, eps=1e-6, device="musa", dtype=torch.bfloat16)
    x = torch.randn(5, 2048, device="musa", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    with torch.no_grad():
        layer.weight.normal_()
        fused, saved_residual = norm.rms_norm(x, layer.weight, layer.eps, residual=residual)
    summed = (x + residual).requires_grad_()
    with patch.object(norm, "rms_norm", wraps=norm.rms_norm) as kernel:
        actual = layer(summed)
    kernel.assert_called_once()
    assert_bytes(saved_residual, summed)
    assert_bytes(actual, fused)
    actual.sum().backward()
    for grad in (summed.grad, layer.weight.grad):
        assert grad.isfinite().all() and grad.count_nonzero()
