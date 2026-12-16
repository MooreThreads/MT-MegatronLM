"""Aligned MUSA fused QK-Norm + RoPE wrapper delegating to RL-Kernel."""

from rl_engine.backends.musa.rope.fused_qk_norm_neox import fused_qk_norm_rope

__all__ = ["fused_qk_norm_rope"]
