"""Aligned MUSA interleaved RoPE wrapper delegating to RL-Kernel."""

from rl_engine.backends.musa.rope.interleaved import interleaved_rope

__all__ = ["interleaved_rope"]
