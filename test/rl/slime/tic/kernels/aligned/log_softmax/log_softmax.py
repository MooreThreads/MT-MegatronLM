"""Aligned MUSA log_softmax wrapper delegating to RL-Kernel."""

from rl_engine.backends.musa.logprob.log_softmax import log_softmax

__all__ = ["log_softmax"]
