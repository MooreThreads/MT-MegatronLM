"""Function-level patch for Slime log-probability calculation."""

import os
from functools import wraps

import torch

from musa_titan.utils.patching import replace_attr

from slime.utils import ppo_utils as module

try:
    from rl_engine.backends.musa.logprob.log_softmax import log_softmax

    have_rl_kernel_log_softmax = True
except ImportError:
    have_rl_kernel_log_softmax = False


@wraps(module._calculate_log_probs_and_entropy_chunk)
def _calculate_log_probs_and_entropy_chunk(*args, **kwargs):
    if os.getenv("USE_RL_ALIGNED_LOG_PROB") == "1":
        if not have_rl_kernel_log_softmax:
            raise ImportError("USE_RL_ALIGNED_LOG_PROB=1 requires RL-Kernel log_softmax.")

        logits, tokens, tp_group = args[:3]
        with_entropy = kwargs["with_entropy"]
        with_entropy_grad = kwargs.get("with_entropy_grad", True)
        log_prob_keep_mask = kwargs["log_prob_keep_mask"]

        if log_prob_keep_mask is not None:
            raise ValueError("USE_RL_ALIGNED_LOG_PROB=1 requires log_prob_keep_mask=None.")

        # HACK(@dinglei): for rl align
        # Keep Slime's entropy calculation and only track its gradients when
        # entropy contributes to the training loss.
        entropy = None
        if with_entropy:
            with torch.set_grad_enabled(torch.is_grad_enabled() and with_entropy_grad):
                entropy = module._VocabParallelLogProbEntropy.apply(
                    logits, tokens, None, tp_group, True, with_entropy_grad
                )[1]

        # Match SGLang's reduction order by running the same batch-invariant FP32
        # log_softmax over the full vocabulary before selecting each target token.
        log_probs = log_softmax(logits.float(), dim=-1)
        return log_probs.gather(-1, tokens.unsqueeze(-1)), entropy
        # HACK END
    else:  # upstream implementation
        return _calculate_log_probs_and_entropy_chunk.__wrapped__(*args, **kwargs)


replace_attr(
    module,
    "_calculate_log_probs_and_entropy_chunk",
    _calculate_log_probs_and_entropy_chunk,
    reason="Match SGLang's unmasked token log probabilities with RL-Kernel's FP32 log_softmax.",
    upstream_path="slime.utils.ppo_utils._calculate_log_probs_and_entropy_chunk",
    commits={"slime": "e3b669fd1919b12e9c30749cbb11becfd6a271ce"},
    authored={
        "author": "dinglei",
        "modified_date": "2026-12-13",
        "upstream": {
            "slime": {
                "branch": "main",
                "commit": "e3b669fd1919b12e9c30749cbb11becfd6a271ce",
                "commit_date": "2026-11-27T16:04:26+08:00",
            },
        },
    },
    current_path="musa_titan/rl/slime_musa/utils/ppo_utils.py",
    commit_branch_verified=True,
)
