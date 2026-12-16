# Training-Inference Consistency (TIC)

[简体中文](tic.zh-CN.md)

Training-Inference Consistency (TIC) aligns forward logits and per-token log probabilities (`log_prob`) between the training and rollout engines in reinforcement learning (RL). On MUSA, Megatron-MUSA-Titan and Transformer Engine (TE) use the same batch-invariant implementations of key forward operators as the inference engine, such as SGLang. These implementations come from `RL-Kernel`, muDNN, and MATE.

## Background and motivation

In RL algorithms such as GRPO and PPO, one engine generates rollouts and another trains the policy. Even with identical weights and inputs, the engines can produce different `log_prob` values. Differences can arise from the choice of kernels, the order of floating-point reductions, or the order in which mixture-of-experts (MoE) layers route tokens and combine expert outputs.

- **Training stability.** Matching rollout and recomputed log probabilities prevents numerical drift from distorting importance sampling ratios and introducing unintended off-policy bias.
- **Cross-framework debugging.** When the engines use the same forward operators, it is easier to identify the first layer where their outputs diverge.
- **Determinism and reproducibility.** Batch-invariant operators keep forward results stable as batch size, padding, and the number of tokens assigned to each expert change.

## Requirements

### Hardware and software

- **MUSA architecture** `mp_31`
- **Dependencies** `torch_musa`, muDNN, Triton, and MATE
- **Companion repositories** `Megatron-MUSA-Titan`, `TransformerEngine`, and `RL-Kernel` (`rl_engine.backends.musa`)

### Precision and quantization

- **Precision.** Activations and model weights use **BF16**. `log_softmax`, the routing probabilities produced by the router, and the accumulation of weighted expert outputs use FP32.
- **Quantization.** The configurations in this guide use unquantized BF16 tensors. The aligned SwiGLU kernel in RL-Kernel requires BF16 inputs and outputs. TE's aligned unpermute operation does not support FP8. Batch-invariant GEMM raises `NotImplementedError` for custom quantized tensors.

## Enable TIC

Set the environment variables, install the Megatron-MUSA-Titan patches, and configure the Megatron training arguments for your model.

### Environment variables

The following settings control operator selection in Titan, TE, and RL-Kernel and enable batch-invariant execution in the underlying libraries.

| Environment variable | Default | Component | Effect when set to `1` |
| :--- | :--- | :--- | :--- |
| `USE_RL_ALIGNED_RMSNORM` | `0` (unset) | `TransformerEngine` | Routes the unquantized MUSA forward pass of `ops.RMSNorm` and `apply_normalization` to the batch-invariant `rms_norm` in `RL-Kernel`. |
| `USE_RL_ALIGNED_ATTENTION` | `0` (unset) | `Megatron-MUSA-Titan` / `TransformerEngine` | Titan handles NeoX and interleaved RoPE for packed THD inputs. For DeepSeek-V2, Titan calls MATE for the absorbed MQA forward pass and the MHA backward pass. For Qwen3, TE calls MATE directly for GQA. |
| `USE_RL_ALIGNED_MOE` | `0` (unset) | `Megatron-MUSA-Titan` / `TransformerEngine` | Enables TE fused TopK routing. TE defers weighting expert outputs until `moe_unpermute`, which accumulates them in TopK slot order. TE `ops.SwiGLU` calls the aligned RL-Kernel forward implementation. DeepSeek-V2 applies the routing scale when adding the shared expert output. |
| `USE_RL_ALIGNED_LOG_PROB` | `0` (unset) | `Megatron-MUSA-Titan` (Slime) | Replaces Slime's `log_prob` calculation for unmasked, full-vocabulary logits with the batch-invariant FP32 `log_softmax` from `RL-Kernel`, including autograd support. |
| `TE_BATCH_INVARIANT_GEMM` | `0` | `TransformerEngine` | Enables `batch_invariant` in the TE GEMM extension via `muDNN::SetBatchInvariant`. |
| `TORCH_MUDNN_BATCH_INVARIANT_GEMM` | `0` | `torch_musa` / muDNN | Enables batch-invariant GEMM for PyTorch on MUSA. Use it together with `TE_BATCH_INVARIANT_GEMM=1`. |
| `MATE_ENABLE_BATCH_INVARIANT` | `0` | MATE | Enables batch-invariant attention kernels in MATE. |
| `SLIME_MUSA_PATCH_AT_STARTUP` | `0` | `Megatron-MUSA-Titan` | In Slime jobs running on Ray, calls `musa_titan.apply_rl_patch()` at process startup to install the Slime and Megatron patches. |

### Quick start

#### 1. Configure the launch environment

Set `SLIME_PATH` and `MEGATRON_PATH` in the Slime launch script. Add the source directories to `PYTHONPATH` so that Python loads Titan's `sitecustomize.py`. For Ray jobs, put the following names and values in the `env_vars` section of `runtime_env.yaml`. For a shell session, use these exports.

```bash
export SLIME_ACCELERATOR=musa
export SLIME_MUSA_PATCH_AT_STARTUP=1

# TIC operators
export USE_RL_ALIGNED_RMSNORM=1
export USE_RL_ALIGNED_ATTENTION=1
export USE_RL_ALIGNED_MOE=1
export USE_RL_ALIGNED_LOG_PROB=1

# Batch-invariant GEMM and attention
export TE_BATCH_INVARIANT_GEMM=1
export TORCH_MUDNN_BATCH_INVARIANT_GEMM=1
export MATE_ENABLE_BATCH_INVARIANT=1
export MATE_MUSA_ARCH_LIST=3.1
```

#### 2. Install the patches in a standalone Megatron process

For standalone Megatron, leave `SLIME_MUSA_PATCH_AT_STARTUP` unset, keep the operator settings, and call the following function before building the model. The Slime startup hook installs the Slime-specific `log_prob` patch.

```python
import musa_titan

musa_titan.apply_rl_patch()
```

#### 3. Required Megatron training arguments

**Common arguments**

Both models use TE SwiGLU, dropless AlltoAll dispatch, and fused routing.

```text
--normalization RMSNorm
--qk-layernorm
--swiglu
--use-te-activation-func
--no-bias-swiglu-fusion
--disable-bias-linear
--position-embedding-type rope
--no-rope-fusion
--moe-router-score-function softmax
--moe-router-fusion     # --moe-router-dtype defaults to None
--moe-permute-fusion    # TE defaults to map_type="mask"
--moe-token-dispatcher-type alltoall
--moe-grouped-gemm
--tensor-model-parallel-size 1
--context-parallel-size 1
--expert-tensor-parallel-size 1
--attention-softmax-in-fp32
--attention-dropout 0.0
--hidden-dropout 0.0
--disable-bf16-reduced-precision-matmul
```

**Model-specific arguments**

| Setting | DeepSeek-V2 | Qwen3-30B-A3B |
| :--- | :--- | :--- |
| Attention backend | `attention_backend=auto` (default) | `--attention-backend flash` |
| Routing order | `--moe-router-pre-softmax` applies softmax before TopK selection | `moe_router_pre_softmax=False` (default) selects the TopK experts first, then normalizes their scores |
| Routing scale | `--moe-router-topk-scaling-factor 2.643` | `moe_router_topk_scaling_factor=None` (default) |
| Load balancing | `--moe-router-load-balancing-type seq_aux_loss` | `moe_router_load_balancing_type=aux_loss` (default) |

> [!TIP]
> For SGLang rollouts, use `--sglang-attention-backend fa3` and `--sglang-sampling-backend pytorch` with `SGLANG_MUSA_GEMV_AUTOTUNE_MAX_TOKENS=0` and `SGLANG_DEEPEP_BF16_DISPATCH=1` for both models. Add `--sglang-disable-shared-experts-fusion` for DeepSeek-V2 only. Both models use `--rollout-temperature 1.0 --rollout-top-p 1.0 --rollout-top-k -1` during training so that the rollout distribution matches the actor's full-vocabulary scoring.

## Validated model architectures

- **DeepSeek-V2** (MLA + MoE)
- **Qwen3-30B-A3B** (GQA + MoE)

## Implementation details

Three components implement TIC on MUSA.

- **`RL-Kernel`** (`rl_engine.backends.musa`) provides the batch-invariant Triton and native `.mu` kernels that training and inference share.
- **`TransformerEngine`** reads the RMSNorm, MoE, and GEMM switches in `transformer_engine/pytorch/rl_align.py`. `DotProductAttention.forward` reads `USE_RL_ALIGNED_ATTENTION` directly to select MATE for Qwen3's packed THD inputs.
- **`Megatron-MUSA-Titan`** patches Megatron-LM and Slime to handle RoPE and MLA, defer expert weighting, combine outputs in TopK slot order, and replace the Slime `log_prob` calculation.

### Operator call paths

The diagrams trace the Qwen3-30B-A3B training forward pass from the Megatron and Slime callers through the Python wrappers to the underlying kernels.

**Default operator calls**

![Default operator calls for Qwen3-30B-A3B](assets/megatron-inconsistent.en.png)

By default, TE selects the attention backend through `get_attention_backend`. For Qwen3, `--attention-backend flash` selects FlashAttention. Slime uses `_VocabParallelLogProbEntropy` to compute `log_prob`.

**Operator calls with TIC enabled**

![Qwen3-30B-A3B operator calls with TIC enabled](assets/megatron-consistent.en.png)

### Source layout

```text
musa_titan/
├── megatron/__init__.py                       # Set USE_RL_ALIGNED_MOE=1 before the first import to register both MoE patches.
├── megatron/core/
│   ├── models/common/embeddings/rope_utils.py  # Packed THD RoPE (interleaved / NeoX)
│   └── transformer/
│       ├── multi_latent_attention.py          # Absorbed MQA forward and MHA backward
│       └── moe/
│           ├── token_dispatcher.py            # Unpermute and combine in TopK slot order
│           └── moe_layer.py                   # Deferred scaling and shared expert addition
└── rl/slime_musa/
    ├── __init__.py                            # Register the log-probability patch. It checks USE_RL_ALIGNED_LOG_PROB at call time.
    └── utils/ppo_utils.py                     # Full-vocabulary FP32 log_softmax
```

### 1. RMSNorm and residual connections

Set `USE_RL_ALIGNED_RMSNORM=1`.

When `is_aligned_rmsnorm_enabled()` returns `True`, both `ops.RMSNorm.op_forward` in `ops/basic/rmsnorm.py` and `apply_normalization` in `module/_common.py` call `rl_engine.backends.musa.norm.rms_norm(..., return_aux=True)`. The kernel returns the normalized output and the FP32 reciprocal standard deviation (`rstd`). TE uses its native RMSNorm backward implementation.

Both training and inference add residuals in BF16. Titan therefore needs no separate patch for normalization or FP32 residual addition.

### 2. Rotary position embeddings (RoPE)

Set `USE_RL_ALIGNED_ATTENTION=1`.

Titan replaces `megatron.core.models.common.embeddings.rope_utils.apply_rotary_pos_emb` in `musa_titan/megatron/core/models/common/embeddings/rope_utils.py`. With packed THD inputs and `context_parallel_size == 1`, the patch uses `cu_seqlens` to compute each token's position within its own sequence. It then selects the appropriate kernel from `rl_engine.backends.musa.rope`.

- **Interleaved RoPE (DeepSeek-V2 MLA).** MLA retrieves cosine and sine values from the YaRN cache. It passes `mla_rotary_interleaved=True` when rotating `q_pe` and `k_pe`, selecting `interleaved.interleaved_rope` with a rotary dimension of 64. The global `rotary_interleaved` setting remains `False`.
- **NeoX RoPE (Qwen3-30B-A3B).** Titan replaces `RotaryEmbedding.forward` to concatenate cosine and sine values along the last dimension and cache them in BF16. Q and K share this cache. Each calls `neox.neox_rope` with a rotary dimension of 128.

### 3. Attention (DeepSeek-V2 MLA and Qwen3 GQA)

Set `USE_RL_ALIGNED_ATTENTION=1` to select the aligned attention path and `MATE_ENABLE_BATCH_INVARIANT=1` to enable batch-invariant MATE kernels.

**DeepSeek-V2 (multi-head latent attention, MLA)**

In `musa_titan/megatron/core/transformer/multi_latent_attention.py`, Titan replaces `MLASelfAttention.get_query_key_value_tensors` and `MultiLatentAttention._run_core_attention`. The `_AbsorbedMLAMQAAttention` autograd function uses absorbed multi-query attention (MQA) for the forward pass and standard multi-head attention (MHA) for the backward pass.

- **Forward pass.** TE `RMSNorm` performs `kv_layernorm`. Titan projects `q_nope` into the compressed KV space of `c_kv` using the same weight layout and `torch.bmm` order as SGLang. It packs `k_pe` and `c_kv` from variable-length THD sequences into a paged KV cache (default `page_size=64`) and calls `mate.mha_interface.flash_attn_with_kvcache` for absorbed MQA.
- **Backward pass.** Titan reconstructs per-head keys and values and calls `flashattn_varlen_bwd_interface` for standard MHA. The Q and K head dimensions are 192, and the V head dimension is 128.

**Qwen3-30B-A3B (grouped-query attention, GQA)**

Megatron's `TEDotProductAttention` calls TE's `DotProductAttention.forward` in `transformer_engine/pytorch/attention/dot_product_attention/dot_product_attention.py`.

- For the packed THD configuration in this guide, TE calls `mate.mha_interface.flash_attn_varlen_func` directly before the usual backend selection step. It passes contiguous Q, K, and V tensors, sequence boundaries, and maximum sequence lengths.
- TE sets `causal=True`, `backend="mutlass"`, and `num_splits=1`, and uses MATE's default for `pack_gqa`. It calls `output.flatten(1)` to flatten the head and feature dimensions before returning the result.

### 4. Matrix multiplication (GEMM)

Set `TE_BATCH_INVARIANT_GEMM=1` and `TORCH_MUDNN_BATCH_INVARIANT_GEMM=1`.

- TE's `cpp_extensions/gemm.py` calls `is_batch_invariant_gemm_enabled()` when checking for custom quantized inputs. `transformer_engine/common/gemm/mudnn_gemm.cpp` reads `TE_BATCH_INVARIANT_GEMM` directly and calls muDNN's `SetBatchInvariant` for matrix multiplication, batched matrix multiplication, and grouped matrix multiplication.
- `TORCH_MUDNN_BATCH_INVARIANT_GEMM` controls matrix multiplications issued by `torch_musa`, including the `torch.bmm` calls in DeepSeek-V2's absorbed MLA forward pass.

### 5. MoE routing, expert computation, and combination

Set `USE_RL_ALIGNED_MOE=1`.

1. **TopK routing (TE and RL-Kernel).** With `--moe-router-fusion`, Megatron calls TE's `FusedTopkScoreFunction`. The aligned path uses two-dimensional BF16 logits on MUSA, a `BYTEMAP` routing map, no expert grouping, and no expert bias. `rl_engine.backends.musa.moe.topk.route_topk_with_aux` selects the kernel by looking up `(score_function, pre_softmax, renormalize, num_experts, topk)` in the `RL-Kernel` registry.
   - **DeepSeek-V2** uses `("softmax", pre_softmax=True, renormalize=False, 80, 7)` to select `top7_full_softmax`, which includes a native `.mu` implementation for `mp_31`.
   - **Qwen3** uses `("softmax", pre_softmax=False, renormalize=True, 128, 8)` to select `top8_compact_guarded`.

   The router stores the original TopK expert IDs on `routing_map` as `_topk_order_expert_ids`. This preserves the slot order for accumulation. When `use_pre_softmax=True` and `scaling_factor != 1.0`, Titan applies the scale during postprocessing.
2. **Expert dispatch (TE).** `moe_permute_with_probs` uses `moe_permute` to group tokens by expert and returns one unit weight per output row. Megatron retains the original probabilities in `self.probs` for `moe_unpermute` after FC2 and the return All-to-All exchange.
3. **SwiGLU activation.** With the common training arguments, TE `ops.SwiGLU` calls `rl_engine.backends.musa.activation.swiglu.silu_and_mul_masked_fwd` for the forward pass and `torch.ops.aten._fused_swiglu_backward` for the backward pass. The expert multiplies the activation by the unit weights supplied by TE.
   - **DeepSeek-V2** has an intermediate dimension of 1536 per routed expert. Concatenating the gate and up projections gives an input width of 3072, which uses the Triton implementation.
   - **Qwen3-30B-A3B** has an intermediate dimension of 768 per routed expert. The concatenated width is 1536, which uses the native MUSA `.mu` kernel on `mp_31` when its launch requirements are met.
4. **Unpermute and combine in TopK slot order (Titan, TE, and RL-Kernel).** `musa_titan/megatron/core/transformer/moe/token_dispatcher.py` replaces `MoEAlltoAllTokenDispatcher.combine_postprocess`. It passes the original permutation map, `self.probs`, and `self.routing_map._topk_order_expert_ids` to `transformer_engine.pytorch.permutation.moe_unpermute`. TE reorders the row indices and probabilities into the router's original TopK slot order.

   For BF16 inputs on MUSA and FP32 `merging_probs`, TE's `moe_unpermute_mask_map_forward` calls `rl_engine.backends.musa.moe.combine.combine_in_topk_order`. The kernel accumulates the weighted sum in slot order using FP32 fused multiply-add (FMA) operations. This fixes the order of accumulation even when the physical order of expert rows changes. TE handles gradients with its native fused unpermute backward pass.
5. **Deferred scaling and shared expert addition (Titan).** `musa_titan/megatron/core/transformer/moe/moe_layer.py` wraps `MoELayer.postprocess`. After unpermuting, DeepSeek-V2 calls `torch.add(shared_expert_output, routed, alpha=2.643)` to scale the routed output and add it to the shared expert output in one operation. Qwen3 has no shared expert and returns `routed` directly.

### 6. Log-softmax and token log probabilities

Set `USE_RL_ALIGNED_LOG_PROB=1`.

Titan replaces Slime's `_calculate_log_probs_and_entropy_chunk` in `musa_titan/rl/slime_musa/utils/ppo_utils.py`.

- When `log_prob_keep_mask=None`, the patch applies `log_softmax(logits.float(), dim=-1)` to the full-vocabulary logits it receives, then uses `gather` to select each target token's log probability. If the caller requests entropy, Slime's `_VocabParallelLogProbEntropy` computes it. With alignment enabled, passing a mask raises `ValueError`.
- DeepSeek-V2 has a vocabulary size of `129280`. On `mp_31`, RL-Kernel uses a native `.mu` kernel when the input meets the memory alignment and other launch requirements. Qwen3 has a vocabulary size of `151936` and uses a Triton kernel with `BLOCK_SIZE=1024`. Both paths use `torch.ops.aten._log_softmax_backward_data` for the autograd backward pass.

### Configuration constraints

> [!WARNING]
> The aligned paths require the following settings.
>
> 1. **MoE dispatch and parallelism.** With `USE_RL_ALIGNED_MOE=1`, use dropless `alltoall` dispatch with `--moe-token-dispatcher-type alltoall` and `--moe-permute-fusion`. Set `expert_tensor_parallel_size == 1`, `drop_and_pad=False`, `moe_expert_capacity_factor=None`, `moe_router_padding_for_quantization=False`, and `moe_apply_probs_on_input=False`.
> 2. **Shared expert overlap.** Deferred scaling for pre-softmax routing is incompatible with `moe_shared_expert_overlap=True`.
> 3. **RoPE.** The patch reads `cu_seqlens` directly to compute positions within each sequence. Supply sequence boundaries for packed THD inputs. Both models use `context_parallel_size == 1`.
> 4. **Router registry.** RL-Kernel supports registered `(score_function, pre_softmax, renormalize, num_experts, topk)` combinations only. The current expert counts and TopK values are `80/7` for DeepSeek-V2 and `128/8` for Qwen3. An unregistered combination raises `ValueError: unsupported routing mode`.
> 5. **Log probabilities.** Aligned scoring requires `log_prob_keep_mask=None` and full-vocabulary logits on the current rank. Both models use `tensor_model_parallel_size == 1`.
> 6. **Quantization and custom tensors.** `TE_BATCH_INVARIANT_GEMM=1` does not support custom quantized tensors. The aligned RMSNorm, SwiGLU, and unpermute paths use unquantized BF16 activations.

> [!NOTE]
> Batch-invariant GEMM, deterministic reductions, and full-vocabulary `log_softmax` can reduce throughput compared with the default kernels. These operations keep numerical results consistent between training and inference.

## Operator test results

On December 15, 2026, all 115 batch-invariance tests across seven operators passed on an MTT S5000. [Full test report](../../../test/rl/slime/tic/kernels/report/run-20261215-164035-uappqea_/summary.md)

### Batch invariance

| Operator | Batch-Invariant |
| --- | ---: |
| `attention` | PASS (11/11) |
| `gemm` | PASS (17/17) |
| `log_softmax` | PASS (2/2) |
| `rmsnorm` | PASS (48/48) |
| `rope` | PASS (14/14) |
| `swiglu` | PASS (3/3) |
| `topk` | PASS (20/20) |

### Absolute errors against the FP64 reference

For each implementation, the tests compute the mean and maximum absolute errors for each case and output. Each column shows the highest recorded value for that metric. The `sglang` row for SwiGLU uses the masked implementation.

<table>
<thead><tr><th>Operator</th><th>Implementation</th><th>Mean Abs Diff</th><th>Max Abs Diff</th></tr></thead>
<tbody>
<tr><td rowspan="2" align="center" valign="middle"><code>attention</code></td><td>aligned (MATE varlen)</td><td align="right"><code>4.58e-04</code></td><td align="right"><code>1.05e-02</code></td></tr>
<tr><td>aligned (MATE kvcache)</td><td align="right"><code>3.89e-04</code></td><td align="right"><code>9.39e-03</code></td></tr>
<tr><td rowspan="3" align="center" valign="middle"><code>gemm</code></td><td>aligned (muDNN batch-invariant torch.mm)</td><td align="right"><code>7.22e-04</code></td><td align="right"><code>7.81e-03</code></td></tr>
<tr><td>megatron</td><td align="right"><code>7.22e-04</code></td><td align="right"><code>7.81e-03</code></td></tr>
<tr><td>sglang</td><td align="right"><code>7.22e-04</code></td><td align="right"><code>7.81e-03</code></td></tr>
<tr><td rowspan="2" align="center" valign="middle"><code>log_softmax</code></td><td>aligned</td><td align="right"><code>6.34e-07</code></td><td align="right"><code>1.58e-06</code></td></tr>
<tr><td>sglang</td><td align="right"><code>6.34e-07</code></td><td align="right"><code>1.58e-06</code></td></tr>
<tr><td rowspan="3" align="center" valign="middle"><code>rmsnorm</code></td><td>aligned</td><td align="right"><code>1.49e-03</code></td><td align="right"><code>5.83e-02</code></td></tr>
<tr><td>megatron</td><td align="right"><code>1.49e-03</code></td><td align="right"><code>5.83e-02</code></td></tr>
<tr><td>sglang</td><td align="right"><code>1.49e-03</code></td><td align="right"><code>3.12e-02</code></td></tr>
<tr><td rowspan="3" align="center" valign="middle"><code>rope</code></td><td>aligned</td><td align="right"><code>2.15e-03</code></td><td align="right"><code>1.26e-01</code></td></tr>
<tr><td>megatron</td><td align="right"><code>2.52e-03</code></td><td align="right"><code>1.32e-01</code></td></tr>
<tr><td>sglang</td><td align="right"><code>1.65e-03</code></td><td align="right"><code>4.17e-02</code></td></tr>
<tr><td rowspan="3" align="center" valign="middle"><code>swiglu</code></td><td>aligned</td><td align="right"><code>4.50e-04</code></td><td align="right"><code>3.12e-02</code></td></tr>
<tr><td>megatron</td><td align="right"><code>4.50e-04</code></td><td align="right"><code>3.12e-02</code></td></tr>
<tr><td>sglang</td><td align="right"><code>4.50e-04</code></td><td align="right"><code>3.12e-02</code></td></tr>
<tr><td rowspan="3" align="center" valign="middle"><code>topk</code></td><td>aligned</td><td align="right"><code>7.02e-09</code></td><td align="right"><code>7.60e-08</code></td></tr>
<tr><td>megatron</td><td align="right"><code>1.72e-04</code></td><td align="right"><code>1.93e-03</code></td></tr>
<tr><td>sglang</td><td align="right"><code>7.67e-09</code></td><td align="right"><code>6.13e-08</code></td></tr>
</tbody>
</table>

## Roadmap

- **Model and routing coverage.** Support more model architectures, `(num_experts, topk)` combinations, scoring functions, and context parallelism with CP > 1.
- **Precision.** Explore alignment for low-precision formats such as FP8 and for quantized models.
- **Performance.** Optimize native MUSA `.mu` kernels and paged MLA cache packing to reduce training time and memory use.
- **Automated validation.** Extend end-to-end consistency regression tests across `Megatron-MUSA-Titan`, `TransformerEngine`, `RL-Kernel`, and inference engines.
