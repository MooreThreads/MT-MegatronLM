"""Aligned MUSA masked SwiGLU wrapper delegating to RL-Kernel."""

from rl_engine.backends.musa.activation.swiglu import silu_and_mul_masked_fwd

__all__ = ["silu_and_mul_masked_fwd"]
