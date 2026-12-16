"""Aligned MUSA fused add + RMSNorm wrapper delegating to RL-Kernel."""

from rl_engine.backends.musa.norm.fused_add_rmsnorm import fused_add_rmsnorm

__all__ = ["fused_add_rmsnorm"]
