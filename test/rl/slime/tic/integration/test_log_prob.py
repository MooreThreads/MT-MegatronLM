"""Exercise Slime's public scoring API, including chunked backward recomputation."""

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from .checks import assert_bytes


@pytest.fixture(scope="module")
def ppo_utils(aligned_runtime):
    import musa_titan
    import slime

    with pytest.MonkeyPatch.context() as env:
        env.setenv("SLIME_PATH", os.getenv("SLIME_PATH", str(Path(slime.__file__).resolve().parents[1])))
        env.setenv("SLIME_MUSA_PATCH_AT_STARTUP", "1")
        musa_titan.apply_rl_patch()
        from slime.utils import ppo_utils

        registered = sys.modules["musa_titan.rl.slime_musa.utils.ppo_utils"]
        assert (
            ppo_utils._calculate_log_probs_and_entropy_chunk
            is registered._calculate_log_probs_and_entropy_chunk
        )
        yield ppo_utils


@pytest.fixture(params=[129280, 151936], ids=["deepseek", "qwen3"])
def scores(request):
    vocab = request.param
    logits = torch.randn(5, vocab, device="musa", dtype=torch.bfloat16, requires_grad=True)
    tokens = torch.tensor([0, 1, 11, 2048, vocab - 1], device="musa")
    return logits, tokens


@pytest.mark.parametrize("chunk_size", [-1, 2])
def test_log_prob_matches_rl_kernel(ppo_utils, scores, chunk_size):
    from rl_engine.backends.musa.logprob.log_softmax import log_softmax

    logits, tokens = scores
    actual, entropy = ppo_utils.calculate_log_probs_and_entropy(logits, tokens, None, chunk_size=chunk_size)
    expected = log_softmax(logits.float(), dim=-1).gather(-1, tokens[:, None])
    assert entropy is None
    assert_bytes(actual, expected)
    grad = torch.autograd.grad(actual.sum(), logits)[0]
    assert grad.isfinite().all() and grad.count_nonzero()
    assert_bytes(grad, torch.autograd.grad(expected.sum(), logits)[0])


@pytest.mark.parametrize("with_grad", [False, True])
def test_log_prob_preserves_entropy(ppo_utils, scores, with_grad):
    logits, tokens = scores
    native = ppo_utils._calculate_log_probs_and_entropy_chunk.__wrapped__
    kwargs = dict(with_entropy=True, with_entropy_grad=with_grad, log_prob_keep_mask=None)
    _, expected = native(logits, tokens, None, **kwargs)
    values, entropy = ppo_utils.calculate_log_probs_and_entropy(logits, tokens, None, chunk_size=2, **kwargs)
    assert_bytes(entropy, expected)
    assert entropy.requires_grad == with_grad
    assert values.requires_grad
    if with_grad:
        assert_bytes(
            torch.autograd.grad(entropy.sum(), logits)[0], torch.autograd.grad(expected.sum(), logits)[0]
        )


@pytest.mark.parametrize("chunk_size", [-1, 2])
def test_log_prob_rejects_keep_mask(ppo_utils, scores, chunk_size):
    logits, tokens = scores
    with pytest.raises(ValueError, match="log_prob_keep_mask=None"):
        ppo_utils.calculate_log_probs_and_entropy(
            logits, tokens, None, log_prob_keep_mask=logits > 0, chunk_size=chunk_size
        )


@pytest.mark.parametrize("flag", [None, "0"])
def test_log_prob_uses_slime_when_disabled(ppo_utils, scores, monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("USE_RL_ALIGNED_LOG_PROB")
    else:
        monkeypatch.setenv("USE_RL_ALIGNED_LOG_PROB", flag)
    logits, tokens = scores
    kwargs = dict(with_entropy=True, with_entropy_grad=False, log_prob_keep_mask=logits > 0)
    wrapper = ppo_utils._calculate_log_probs_and_entropy_chunk
    with patch.object(wrapper, "__wrapped__", wraps=wrapper.__wrapped__) as native:
        ppo_utils.calculate_log_probs_and_entropy(logits, tokens, None, **kwargs)
    native.assert_called_once_with(logits, tokens, None, **kwargs)
