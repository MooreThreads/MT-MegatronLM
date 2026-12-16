# Attention 前向精度测试

测试脚本位于 rl-align-kernerls，使用 pytest 和显式源码路径测试 operator-lab
主 checkout 中的三个对齐实现；本仓库不复制 attention 实现或构建产物：

- `attention/fp32_softmax_asm/`：Megatron / SGLang varlen ASM 对齐组合。
- `attention/with_cache_asm/`：直接读取 KV cache 的 ASM。
- `attention/with_cache_mutlass_aligned/`：与 ASM 对齐的 MUTLASS。

仅覆盖 MUSA/MP31、BF16 输入、D=128、causal、无 dropout、无 KV split 的前向。
FP32 用于独立参考值和 LSE，不是被测算子的输入 dtype。不包含原生 attention、
backward 或 benchmark；FP16、滑窗、RoPE 和非 causal 不在支持范围内。

## 文件与运行

| 文件 | 职责 |
| --- | --- |
| `conftest.py` | MUSA fixture、实际入口/ASM object 校验、独立 FP32 reference、cache 构造和比较工具 |
| `test_accuracy.py` | varlen/cache 的前向精度、跨实现逐位对齐、输入保护和参数检查 |
| `test_batch_invariant.py` | batch/重复、长序列、页布局、prefill/decode 与连续 cache 重排不变性 |

从 rl-align-kernerls 仓库根目录运行，将变量改为实际外部目录：

```bash
operator_lab=/path/to/operator-lab
python -m pytest tests/ops/attention --rootdir=. -v -ra \
  --attention-source-dir "$operator_lab/attention"
```

需要已有 PyTorch/TorchMUSA、pytest、MATE 0.2.3、MUSA toolkit、TVM-FFI 及对应 ASM
构建依赖。先按各算子 README 的说明完成构建：

```bash
python "$operator_lab/attention/fp32_softmax_asm/validate.py" --side megatron
python "$operator_lab/attention/fp32_softmax_asm/validate.py" --side sglang
python "$operator_lab/attention/with_cache_asm/build.py"
```

构建依赖沿用算子本身的 renderer、assembler 和 Python 环境。测试不自动安装依赖，
也不静默重建过期 ASM。缺少源码路径、MUSA、object 或 hash 不匹配时明确失败，不回退 CPU、
不以全部 skip 算通过。运行前使用 `mthreads-gmi` 确认设备状态；可通过
`MUSA_VISIBLE_DEVICES` 选择目标卡。测试复用已有 JIT 编译机制。

## 独立精度与逐位一致性

固定种子在 CPU 生成 Q/K/V，先转换为 BF16，再将同一份量化后的数据用于 MUSA
执行和 CPU FP32 参考。GQA/MQA 在参考计算中显式展开 KV heads。

```text
scores = FP32(Q) @ FP32(K).T * scale
mask[i, j] = (j <= i + Lkv - Lq)
P = softmax(masked_scores)
output_ref = P @ FP32(V)
lse_ref = logsumexp(masked_scores)
```

这是右下对齐的 causal mask。decode 的 `Lq=1` 能看到全部有效 KV，不能直接把
`is_causal=True` 的左上三角 mask 用于不等长 Q/K。参考公式另与显式相同 mask 的
PyTorch CPU SDPA math backend 交叉检查，不调用被测算子或其 softmax 代码。

| 检查对象 | 判定 |
| --- | --- |
| BF16 output 转 FP32，与独立参考比较 | `atol=2e-2, rtol=2e-2`，沿用 RL-Kernel 的 BF16 forward 门槛 |
| FP32 LSE 与独立 `logsumexp` 比较 | `atol=2e-5, rtol=2e-5`，本地 LSE 检查门槛 |
| Megatron / SGLang varlen ASM | output 和有效 LSE 原始字节完全一致 |
| cache ASM / MUTLASS 与 SGLang varlen | output 和 LSE 原始字节完全一致 |
| 重复执行、batch、页布局和 prefill/decode | output 和 LSE 原始字节完全一致 |
| cache、输入和元数据保护 | 完整字节比较，包括未使用 cache 中的 NaN 位模式 |

所有输出及有效 LSE 要求 finite，并检查 shape/dtype/device。
Megatron varlen LSE 从 `[B,H,max_Q]` 按有效 token 转成 `[H,total_Q]`，只做索引拼接。
两份 varlen ASM 的 causal offset 约定不同，因此跨端比较仅使用每条序列 `Lq=Lk`。
不等长 Q/K 的 cache 对照使用 SGLang varlen。

## 测试矩阵

默认 head 配置为 `(Hq,Hkv)=(32,4)`，scale 为 `128**-0.5`。
各组单独参数化，不将所有维度交叉展开。

| 测试组 | 参数/输入 | 检查 |
| --- | --- | --- |
| Varlen 精度 | `[L]`，`L=1,63,64,65,127,128,129,255,256,257,511,1024`；另有 `[129,17]`、`[17,129]`；seed=731 | 两端对独立参考的精度及两端 output/LSE 字节一致 |
| Uniform causal | 长度 129，Q/K 全零 | output 等于可见 V 的均值，LSE 等于可见 token 数的自然对数 |
| Varlen batch/重复 | 目标序列 129，邻居 17，前后位置；每种位置重复 3 次；seed=731/907 | 每个后端的目标序列与单独执行逐位一致 |
| Varlen 长序列 | `[4096,17]`、`[16384,17]`；每端重复 3 次；seed=907 | 跨端及重复逐位一致；此组不构造完整二次方 CPU reference |
| Cache 精度 | 下方 8 组 × ASM/MUTLASS × 只读/追加；seed=731 | 独立 reference、varlen 对齐、重复、完整 cache 和元数据 |
| 页布局 | page size `1,2,4,8,16,32,64,128,256`；Q 长度 `[17,1]`，KV `[257,129]`；两种随机物理页排列 | 每种映射均与同一 varlen 结果逐位一致 |
| Prefill/cached suffix | 总长 257，split=`0,1,128,129` | 追加后输出与完整 prefill 的对应 suffix 逐位一致 |
| 逐 token decode | 总长 9，逐步追加每个新 K/V | 每一步与完整 prefill 对应 query 逐位一致 |
| 连续 cache/API | capacity=257，KV 长度 `[129,257]`，Q 为固定 `[2,17,32,128]`，`cache_batch_idx=[2,0]`，只读/4D 追加 | batch 重排、单请求执行、完整 cache 和长度元数据 |
| Scale | 默认值、`0.1,0.5,0.123457`；Q=17，KV=129 | 独立参考及 varlen 字节对齐 |
| 参数拒绝 | 非 causal、多 split、滑窗、NaN scale、FP32 Q、requires_grad、只传 K 不传 V | 两个 cache 入口均按现有接口拒绝 |

Cache 精度的 8 组：

| Q 长度 | KV 长度 | page size | Hq/Hkv |
| --- | --- | ---: | --- |
| `[1]` | `[1]` | 1 | 32/4 |
| `[1,1]` | `[127,129]` | 16 | 32/4 |
| `[17,1]` | `[257,65]` | 128 | 32/4 |
| `[129,17]` | `[129,17]` | 64 | 32/4 |
| `[65]` | `[255]` | 32 | 8/8（MHA） |
| `[17]` | `[513]` | 128 | 8/1（MQA） |
| `[1]` | `[4096]` | 128 | 32/4 |
| `[17]` | `[16384]` | 256 | 32/4 |

追加用例的旧长度为 `Lkv-Lq`，新 K/V 为 dense 数据对应 suffix。cache 初始化和
期望写入位置由测试独立构造；未使用槽填 NaN。重复调用使用原长度元数据，向相同
目的位置写入相同的新 K/V，检查重复结果和全量存储。MUTLASS 和 ASM 分别使用自己的
cache，避免一个实现的写入替另一个实现掩盖错误。

## 报告范围

pytest 按 `accuracy`、`invariance`、`contract` 汇总通过、失败、错误和跳过数量。
失败信息包含配置参数、seed、误差统计或首个不匹配字节；报告头记录软件版本、设备
及关键源码 SHA256。测试只验收表中前向范围，不宣称 backward、Graph capture、
性能或完整训练链路通过。本 README 不记录实测结果或运行日志位置。

## 参考

参考 RL-Kernel 提交 `49941801f942428fd52ac5b66a1b0c070418724e`：

- [test_attention_correctness.py](https://github.com/RL-Align/RL-Kernel/blob/49941801f942428fd52ac5b66a1b0c070418724e/tests/ops/attention/test_attention_correctness.py)：独立 FP32 SDPA math reference 与 BF16 容差。
- [test_attention.py](https://github.com/RL-Align/RL-Kernel/blob/49941801f942428fd52ac5b66a1b0c070418724e/tests/ops/attention/test_attention.py)：causal、GQA、uniform 输入、batch 不变性及输入保护。
- [test_kv_cache_attention.py](https://github.com/RL-Align/RL-Kernel/blob/49941801f942428fd52ac5b66a1b0c070418724e/tests/ops/attention/test_kv_cache_attention.py)：cache 分割点、逐步 decode 和 prefill 对照。

参考仓库的部分 cache 对照采用容差；本地对齐实现已有逐位约定，因此相关测试使用
原始字节检查。测试自行实现，未引入 RL-Kernel 运行时或 registry 依赖。
