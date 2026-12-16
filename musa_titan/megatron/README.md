# Megatron Patches

This directory contains MUSA adaptations and optimizations shared by Megatron
pretraining and reinforcement-learning training backends.

Code belongs here when it patches Megatron itself and can be reused across
training workflows.

`memory_saver.py` is installed by the shared Megatron patch entry point for
both pretraining and RL. It disables Megatron's memory-saver regions in the
training and dynamic-inference modules and sets the hook mode to `preload`.
Processes that use memory-saver allocations must preload its matching shared
library before Python starts; this behavior is independent of Slime colocate.

Set the alignment flags before startup and call `musa_titan.apply_rl_patch()`
before constructing layers. Operator hooks select implementations from their
call site and configuration. Unsupported aligned routing configurations raise
before experts run so route weights are not silently dropped or scaled twice.

- `USE_RL_ALIGNED_ATTENTION=1` installs packed Neox RoPE for Qwen3. DeepSeek uses
  packed MLA RoPE and the causal Mutlass MLA attention core. The installers live
  in `core/models/common/embeddings/rope_utils.py` and
  `core/transformer/multi_latent_attention.py`.
- `USE_RL_ALIGNED_MOE=1` installs unweighted experts and TopK combine. TE reads the same switch in `ops.SwiGLU` when Megatron uses `--swiglu --use-te-activation-func --no-bias-swiglu-fusion`.
  Qwen3 uses the Top-8 router. DeepSeek uses its Top-7 kernel and shared-expert
  merge. Both routers attach the original `[tokens, K]`
  expert IDs to the final dense routing map so combine can recover slot order.
- `USE_RL_ALIGNED_RMSNORM=1` is handled directly by Transformer Engine's aligned RMSNorm path (with BF16 residual additions on both training and rollout).

The aligned MoE path uses Transformer Engine 2.20.2. Titan passes the original
permutation map, FP32 weights and TopK expert IDs to TE's `moe_unpermute`,
which restores slot order and handles the weighted forward and backward for
BF16 rows.
