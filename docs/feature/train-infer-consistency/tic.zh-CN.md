# 训推一致性（Training-Inference Consistency, TIC）

本文档介绍如何在 MUSA 平台上启用与使用**训推一致性（Training-Inference Consistency，简称 TIC）**特性。该特性通过将训练侧（Megatron-MUSA-Titan + TransformerEngine）与推理侧（如 SGLang）的关键前向算子统一到共享的批次无关实现（`RL-Kernel` / muDNN / MATE），消除强化学习（RL）场景下训练引擎与推理引擎在前向 logits 与 token 级 `log_prob` 上的数值偏差。

算子测试命令、结果概览和 FP64 误差明细见[训推一致性算子测试报告](test-report.md)。

## 背景与动机

在 RL 训练（如 GRPO、PPO）中，rollout 推理与策略训练分属不同引擎，算子实现、浮点归约顺序与 MoE 路由/聚合顺序的差异会导致同权重同输入下的 `log_prob` 漂移。启用训推一致性主要用于：

- **RL 训练稳定性**：消除 rollout 与训练重算之间的隐式 off-policy 偏差，避免重要性采样比值失真。
- **跨框架调试**：统一前向算子路径，便于快速定位训推之间的数值发散层。
- **确定性与可复现性**：使前向输出不依赖 batch size、padding 及专家分桶形态。

## 软硬件与组件要求

### 硬件与软件栈

- **MUSA 架构**：`mp_31`
- **基础依赖**：`torch_musa`、muDNN、Triton、MATE。
- **协同仓库**：`Megatron-MUSA-Titan`、`TransformerEngine`、`RL-Kernel`（`rl_engine.backends.musa`）。

### 精度与配置前置条件

- **支持精度**：**BF16** 激活与权重（`log_softmax`、Router 输出的路由概率与 MoE 聚合累加在 FP32 下完成）。
- **量化限制**：当前配置使用非量化的 BF16 张量。RL-Kernel 的对齐 SwiGLU 要求 BF16 输入和输出，TE 的对齐 Unpermute 不支持 FP8，批大小无关 GEMM 对自定义量化张量会抛出 `NotImplementedError`。

## 如何启用

训推一致性通过**环境变量开关 + Megatron-MUSA-Titan patch 注入 + 配套训练参数**共同启用。

### 环境变量一览

以下为 `Megatron-MUSA-Titan`、`TransformerEngine` 与 `RL-Kernel` 实际读取的核心开关，以及配套底层确定性变量：

| 环境变量 | 默认值 | 生效组件 | 作用说明 |
| :--- | :--- | :--- | :--- |
| `USE_RL_ALIGNED_RMSNORM` | `0`（未设置） | `TransformerEngine` | 设为 `1` 时，在 MUSA 非量化路径下将 `RMSNorm`（含 `ops.RMSNorm` 与 `apply_normalization`）前向分发至 `RL-Kernel` 的批大小无关 `rms_norm`。 |
| `USE_RL_ALIGNED_ATTENTION` | `0`（未设置） | `Megatron-MUSA-Titan` / `TransformerEngine` | 设为 `1` 时，Titan 接管 packed THD RoPE（NeoX / interleaved）。DeepSeek-V2 由 Titan 调用 MATE 实现吸收态 MQA 前向和 MHA 反向，Qwen3 由 TE 直接调用 MATE 执行 GQA。 |
| `USE_RL_ALIGNED_MOE` | `0`（未设置） | `Megatron-MUSA-Titan` / `TransformerEngine` | 设为 `1` 时，两个模型均启用 TE Fused TopK 路由、TE 分发全 1 专家权重和按 TopK 槽位加权的 `moe_unpermute`。TE `ops.SwiGLU` 调用 RL-Kernel 的对齐前向。DeepSeek-V2 在合并共享专家时应用路由缩放系数。 |
| `USE_RL_ALIGNED_LOG_PROB` | `0`（未设置） | `Megatron-MUSA-Titan`（Slime） | 设为 `1` 时，替换 Slime 的 `log_prob` 计算接口，对传入的无掩码全词表 logits 调用 `RL-Kernel` 批大小无关 FP32 `log_softmax`（含 autograd 反向）。 |
| `TE_BATCH_INVARIANT_GEMM` | `0` | `TransformerEngine` | 设为 `1` 时，在 TE GEMM 扩展中启用 `batch_invariant` 标志（对接 `muDNN::SetBatchInvariant`）。 |
| `TORCH_MUDNN_BATCH_INVARIANT_GEMM` | `0` | `torch_musa` / muDNN | 设为 `1` 时，在 PyTorch MUSA / muDNN 侧启用批大小无关 GEMM（需与 `TE_BATCH_INVARIANT_GEMM=1` 配合）。 |
| `MATE_ENABLE_BATCH_INVARIANT` | `0` | MATE | 设为 `1` 时，启用 MATE Attention 的批大小无关路径。 |
| `SLIME_MUSA_PATCH_AT_STARTUP` | `0` | `Megatron-MUSA-Titan` | 在 Slime + Ray 场景下设为 `1`，在进程启动时自动调用 `musa_titan.apply_rl_patch()` 注入 Slime 与 Megatron 对齐补丁。 |

### 快速启用示例

#### 1. 在启动环境（如 Ray `runtime_env.yaml` 或 Shell）中配置环境变量

Slime 启动脚本需设置 `SLIME_PATH`、`MEGATRON_PATH`，并在 `PYTHONPATH` 中加入配套源码目录，使 Python 加载 Titan 的 `sitecustomize.py`。使用 Ray 时，将以下变量写入 `runtime_env.yaml` 的 `env_vars`。

```bash
export SLIME_ACCELERATOR=musa
export SLIME_MUSA_PATCH_AT_STARTUP=1

# 训推一致性核心开关
export USE_RL_ALIGNED_RMSNORM=1
export USE_RL_ALIGNED_ATTENTION=1
export USE_RL_ALIGNED_MOE=1
export USE_RL_ALIGNED_LOG_PROB=1

# 底层批大小无关 GEMM 与 Attention
export TE_BATCH_INVARIANT_GEMM=1
export TORCH_MUDNN_BATCH_INVARIANT_GEMM=1
export MATE_ENABLE_BATCH_INVARIANT=1
export MATE_MUSA_ARCH_LIST=3.1
```

#### 2. 在独立 Megatron 进程中显式安装补丁

独立 Megatron 进程省略 `SLIME_MUSA_PATCH_AT_STARTUP`，保留算子开关，在构建模型前手动调用以下入口。Slime 的 `log_prob` 补丁由 Slime 启动钩子安装。

```python
import musa_titan

musa_titan.apply_rl_patch()
```

#### 3. 必需的 Megatron 训练参数

**共用参数**。两种模型统一使用 TE SwiGLU、dropless AlltoAll 和融合路由。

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
--moe-router-fusion     # --moe-router-dtype 默认值为 None
--moe-permute-fusion    # TE 默认 map_type="mask"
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

**按模型选择的参数**

| 配置项 | DeepSeek-V2 | Qwen3-30B-A3B |
| :--- | :--- | :--- |
| Attention 后端 | `attention_backend=auto`（默认） | `--attention-backend flash` |
| 路由顺序 | `--moe-router-pre-softmax`，先 softmax 再选 TopK | `moe_router_pre_softmax=False`（默认），先选 TopK 再归一化 |
| 路由缩放 | `--moe-router-topk-scaling-factor 2.643` | `moe_router_topk_scaling_factor=None`（默认） |
| 负载均衡 | `--moe-router-load-balancing-type seq_aux_loss` | `moe_router_load_balancing_type=aux_loss`（默认） |

> [!TIP]
> 在 SGLang rollout 侧，两个模型均使用 `--sglang-attention-backend fa3`、`--sglang-sampling-backend pytorch`，设置 `SGLANG_MUSA_GEMV_AUTOTUNE_MAX_TOKENS=0` 和 `SGLANG_DEEPEP_BF16_DISPATCH=1`。仅 DeepSeek-V2 额外传入 `--sglang-disable-shared-experts-fusion`。两组训练 rollout 均使用 `--rollout-temperature 1.0 --rollout-top-p 1.0 --rollout-top-k -1`，与 actor 的全词表打分保持一致。

## 已验证模型结构

- **DeepSeek-V2**（MLA + MoE）
- **Qwen3-30B-A3B**（GQA + MoE）

## 实现细节

训推一致性采用三层解耦架构：

- **`RL-Kernel`（`rl_engine.backends.musa`）**：承载训练与推理共享的 MUSA 批大小无关核心算子（Triton 与原生 `.mu` 内核）。
- **`TransformerEngine`**：`transformer_engine/pytorch/rl_align.py` 集中读取 RMSNorm、MoE 与 GEMM 开关。`DotProductAttention.forward` 直接读取 `USE_RL_ALIGNED_ATTENTION`，为 Qwen3 的 packed THD 输入选择 MATE。
- **`Megatron-MUSA-Titan`**：仅保留 Megatron-LM 与 Slime 框架层必需的薄补丁（RoPE、MLA、MoE 权重后移与 TopK 顺序聚合、Slime `log_prob` 替换）。

### 算子调用架构对比

以下两图以 Qwen3-30B-A3B 为例，展示 Megatron 训练侧从调用层、Python 封装层到底层算子实现的路由变化。

**默认算子调用路径**

![默认算子调用路径](assets/megatron-inconsistent.png)

当前默认路径由 TE 的 `get_attention_backend` 选择注意力后端。Qwen3 的 `--attention-backend flash` 对应 FlashAttention 路径，Slime 默认通过 `_VocabParallelLogProbEntropy` 计算 `log_prob`。

**启用训推一致性后的算子调用路径：**

![Megatron 一致性算子调用](assets/megatron-consistent.png)

### 代码目录结构

```text
musa_titan/
├── megatron/__init__.py                       # 首次导入前设置 USE_RL_ALIGNED_MOE=1 才会注册两个 MoE 补丁
├── megatron/core/
│   ├── models/common/embeddings/rope_utils.py  # packed THD RoPE（interleaved / NeoX）
│   └── transformer/
│       ├── multi_latent_attention.py          # MLA 吸收态 MQA 前向 + MHA 反向
│       └── moe/
│           ├── token_dispatcher.py            # TopK 槽位顺序 combine / unpermute
│           └── moe_layer.py                   # 延迟 pre-softmax scaling 与 shared expert 累加
└── rl/slime_musa/
    ├── __init__.py                            # 注册 log_prob 补丁，调用时读取 USE_RL_ALIGNED_LOG_PROB
    └── utils/ppo_utils.py                     # 全词表 FP32 log_softmax
```

### 1. RMSNorm 与残差连接

- **控制开关**：`USE_RL_ALIGNED_RMSNORM=1`
- **实现路径**：
  - `TransformerEngine` 的 `ops.RMSNorm.op_forward`（`ops/basic/rmsnorm.py`）与 `apply_normalization`（`module/_common.py`）在 `is_aligned_rmsnorm_enabled()` 返回 `True` 时，直接调用 `rl_engine.backends.musa.norm.rms_norm(..., return_aux=True)` 计算归一化结果与 FP32 `rstd`。
  - 反向传播继续复用 TE 原生 RMSNorm backward，无需额外补丁。
  - 残差相加在训练与推理两侧统一在 BF16 精度下完成，`Megatron-MUSA-Titan` 侧不再需要单独的 norm / FP32 residual-norm 补丁。

### 2. RoPE（旋转位置编码）

- **控制开关**：`USE_RL_ALIGNED_ATTENTION=1`
- **实现路径**：
  - `Megatron-MUSA-Titan` 的 `musa_titan/megatron/core/models/common/embeddings/rope_utils.py` 替换 `megatron.core.models.common.embeddings.rope_utils.apply_rotary_pos_emb`。
  - 在当前 packed THD、`context_parallel_size == 1` 配置下，补丁根据 `cu_seqlens` 计算每个 token 在各自序列内的位置，并按布局调用 `rl_engine.backends.musa.rope` 下的对应算子。
    - **Interleaved 布局（DeepSeek-V2 / MLA）**：MLA 从 YaRN 缓存中取出 cos 和 sin，处理 `q_pe` 和 `k_pe` 时显式传入 `mla_rotary_interleaved=True`，调用 `interleaved.interleaved_rope`。当前旋转维度为 64，全局 `rotary_interleaved` 仍为 `False`。
    - **NeoX 布局（Qwen3-30B-A3B）**：Titan 替换 `RotaryEmbedding.forward`，将 cos 和 sin 沿最后一维拼接并缓存为 BF16。Q、K 共用该缓存，分别调用 `neox.neox_rope`，旋转维度为 128。

### 3. Attention（DeepSeek-V2 MLA / Qwen3 GQA）

- **控制开关**：`USE_RL_ALIGNED_ATTENTION=1` 选择对齐路径，`MATE_ENABLE_BATCH_INVARIANT=1` 启用 MATE 的批大小无关内核。
- **实现路径**：
  - **DeepSeek-V2（MLA）**：`Megatron-MUSA-Titan` 的 `musa_titan/megatron/core/transformer/multi_latent_attention.py` 替换 `MLASelfAttention.get_query_key_value_tensors` 和 `MultiLatentAttention._run_core_attention`，实现吸收态（absorbed）前向与标准 MHA 反向（`_AbsorbedMLAMQAAttention`）：
    - **前向**：复用 TE `RMSNorm` 完成 `kv_layernorm`，将 `q_nope` 按与 SGLang 一致的权重布局与 `torch.bmm` 顺序投影至压缩空间 `c_kv`，并将 ragged THD 格式的 `k_pe`/`c_kv` 打包为分页 KV cache（默认 `page_size=64`），调用 `mate.mha_interface.flash_attn_with_kvcache` 执行吸收态 MQA 前向。
    - **反向**：采用 192/128 维展开的 `flashattn_varlen_bwd_interface` 执行标准 MHA 反向，兼顾前向与推理引擎严格对齐以及训练反向的正确性与效率。
  - **Qwen3-30B-A3B（GQA）**：Megatron 的 `TEDotProductAttention` 调用 TE 的 `DotProductAttention.forward`（`transformer_engine/pytorch/attention/dot_product_attention/dot_product_attention.py`）。
    - 当前 packed THD 配置下，TE 在常规后端选择之前直接调用 `mate.mha_interface.flash_attn_varlen_func`，传入连续的 Q、K、V 张量、分段边界和最大序列长度。
    - TE 指定 `causal=True`、`backend="mutlass"`、`num_splits=1`，沿用 MATE 的 `pack_gqa` 默认值，返回前通过 `output.flatten(1)` 合并头维度。

### 4. GEMM（矩阵乘法）

- **控制开关**：`TE_BATCH_INVARIANT_GEMM=1`、`TORCH_MUDNN_BATCH_INVARIANT_GEMM=1`
- **实现路径**：
  - TE 的 `cpp_extensions/gemm.py` 读取 `is_batch_invariant_gemm_enabled()`，检查自定义量化输入。`transformer_engine/common/gemm/mudnn_gemm.cpp` 直接读取 `TE_BATCH_INVARIANT_GEMM`，通过 muDNN 的 `SetBatchInvariant` 控制矩阵乘、批量矩阵乘和分组矩阵乘。
  - `TORCH_MUDNN_BATCH_INVARIANT_GEMM` 控制 `torch_musa` 发起的矩阵乘，包括 DeepSeek-V2 吸收态 MLA 的 `torch.bmm`。

### 5. MoE 完整对齐链路（Router / Experts / SwiGLU / Unpermute / Shared Expert）

- **控制开关**：`USE_RL_ALIGNED_MOE=1`
- **实现路径**：
  1. **Router TopK（TE + RL-Kernel）**：
     - 训练开启 `--moe-router-fusion` 进入 `TransformerEngine` 的 `FusedTopkScoreFunction`。
     - 当输入为 MUSA BF16 二维 logits、无分组路由/expert bias、使用 `BYTEMAP` 且 `(score_function, pre_softmax, renormalize, num_experts, topk)` 在 `RL-Kernel` 注册表中受支持时，调用 `rl_engine.backends.musa.moe.topk.route_topk_with_aux`：
       - `("softmax", pre_softmax=True, renormalize=False, 80, 7)` → `top7_full_softmax`（含 `mp_31` 原生 `.mu` 路径）
       - `("softmax", pre_softmax=False, renormalize=True, 128, 8)` → `top8_compact_guarded`
     - Router 返回的 `routing_map` 会挂载原始 TopK 索引 `_topk_order_expert_ids`，供后续按槽位顺序聚合使用；当 `use_pre_softmax=True` 且 `scaling_factor != 1.0` 时，缩放系数不在路由阶段乘入，而是延迟至后处理阶段。
  2. **专家分发（TE）**：
     - TE 的 `moe_permute_with_probs` 调用 `moe_permute` 按专家重排 token，为每个输出行返回权重 1。Megatron 将真实路由概率保存在 `self.probs` 中，供 FC2 和 All-to-All 回传后的 `moe_unpermute` 加权使用。
  3. **SwiGLU 激活**：
     - 按共用参数配置后，两个模型均通过 TE `ops.SwiGLU` 调用 `rl_engine.backends.musa.activation.swiglu.silu_and_mul_masked_fwd`，反向调用 `torch.ops.aten._fused_swiglu_backward`。TE 传入的全 1 路由权重在激活后参与相乘。
     - **DeepSeek-V2** 的路由专家中间维度为 1536，拼接 gate 和 up 后输入宽度为 3072，使用 Triton 实现。
     - **Qwen3-30B-A3B** 的路由专家中间维度为 768，拼接后输入宽度为 1536，在 `mp_31` 上满足原生内核条件时使用 MUSA `.mu` 实现。
  4. **TopK 槽位顺序 Unpermute / Combine（Titan + TE + RL-Kernel）**：
     - `musa_titan/megatron/core/transformer/moe/token_dispatcher.py` 替换 `MoEAlltoAllTokenDispatcher.combine_postprocess`，将原始排列映射、`self.probs` 和 `self.routing_map._topk_order_expert_ids` 传给 `transformer_engine.pytorch.permutation.moe_unpermute`，由 TE 按 TopK 槽位顺序整理输入。
     - `TransformerEngine` 的 `moe_unpermute_mask_map_forward` 在满足 MUSA BF16 输入与 FP32 `merging_probs` 条件时，分发至 `rl_engine.backends.musa.moe.combine.combine_in_topk_order`，严格按照 router TopK 槽位顺序以 FP32 FMA 完成加权求和，消除不同专家顺序累加造成的浮点舍入差异；反向复用 TE 原生 fused unpermute backward。
  5. **延迟 Pre-Softmax Scaling 与 Shared Expert 累加（Titan）**：
     - `musa_titan/megatron/core/transformer/moe/moe_layer.py` 包装 `MoELayer.postprocess`。DeepSeek-V2 在 unpermute 后通过 `torch.add(shared_expert_output, routed, alpha=2.643)` 一次完成缩放与共享专家累加。Qwen3 没有共享专家，直接返回 `routed`。

### 6. LogSoftmax 与 Token Log-Probability

- **控制开关**：`USE_RL_ALIGNED_LOG_PROB=1`
- **实现路径**：
  - `Megatron-MUSA-Titan` 的 `musa_titan/rl/slime_musa/utils/ppo_utils.py` 替换 Slime 中的 `_calculate_log_probs_and_entropy_chunk`。
  - 当 `log_prob_keep_mask=None` 时，补丁直接对传入的全词表 logits 调用 `log_softmax(logits.float(), dim=-1)`，再通过 `gather` 提取目标 token 的对数概率。需要熵时，继续使用 Slime 的 `_VocabParallelLogProbEntropy`。启用对齐后，传入掩码会抛出 `ValueError`。
  - DeepSeek-V2 的词表大小为 `129280`，在 `mp_31` 上满足内存对齐等条件时，RL-Kernel 使用原生 `.mu` 内核。Qwen3 的词表大小为 `151936`，使用 `BLOCK_SIZE=1024` 的 Triton 内核。两者均通过 `torch.ops.aten._log_softmax_backward_data` 支持 autograd 反向。

### 约束与注意事项

> [!WARNING]
> 使用当前训推一致性实现时，请注意以下配置约束。
> 1. **MoE 调度与并行约束**：`USE_RL_ALIGNED_MOE=1` 下的对齐专家与 combine 要求使用 dropless `alltoall` 调度（`--moe-token-dispatcher-type alltoall`、`--moe-permute-fusion`），且要求 `expert_tensor_parallel_size == 1`、`drop_and_pad=False`、`moe_expert_capacity_factor=None`、`moe_router_padding_for_quantization=False`、`moe_apply_probs_on_input=False`。
> 2. **Shared Expert 重叠约束**：启用延迟 pre-softmax scaling 时，不兼容 `moe_shared_expert_overlap=True`。
> 3. **RoPE 约束**：对齐补丁直接读取 `cu_seqlens` 计算序列内位置，要求输入提供 packed THD 分段信息。当前两种模型均使用 `context_parallel_size == 1`。
> 4. **Router 注册表约束**：对齐 TopK 路由仅针对 `RL-Kernel` 中已注册的 `(score_function, pre_softmax, renormalize, num_experts, topk)` 组合生效（当前为 DeepSeek-V2 的 `80/7` 与 Qwen3-MoE 的 `128/8`），未注册组合会触发 `ValueError: unsupported routing mode`。
> 5. **LogProb 约束**：对齐打分要求 `log_prob_keep_mask=None`，且当前 rank 已持有完整词表 logits。两个模型均使用 `tensor_model_parallel_size == 1`。
> 6. **量化与自定义张量约束**：`TE_BATCH_INVARIANT_GEMM=1` 不支持自定义量化张量。当前 RMSNorm、SwiGLU 和 Unpermute 对齐配置均使用非量化 BF16 激活。

> [!NOTE]
> 启用批大小无关 GEMM、确定性归约以及全词表汇聚 `log_softmax` 相比默认非确定性高性能模式可能带来一定的吞吐开销，这是为保证训推数值一致性所做的预期权衡。

## 后续规划

训推一致性特性仍在持续完善中，后续规划包括：

- **扩展模型与路由覆盖**：支持更多模型架构、更多 `(num_experts, topk)` 与评分函数组合，以及 Context Parallelism（CP > 1）场景下的对齐能力。
- **扩展精度支持**：探索低精度（如 FP8）训练与推理场景下的一致性方案。
- **性能优化**：持续优化 MUSA 原生 `.mu` 算子与分页 MLA 打包路径，降低一致性模式下的训练与内存开销。
- **自动化验证体系**：完善跨 `Megatron-MUSA-Titan`、`TransformerEngine`、`RL-Kernel` 与推理引擎的端到端数值一致性回归测试。
