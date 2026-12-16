# 训推一致性测试报告

- [算子测试报告](#一算子测试报告)：数值精度和批次不变性。
- [下游数据集影响报告](#二下游数据集影响报告)：SGLang 数据集评分和端到端推理性能。

## 一、算子测试报告

### 测试结果概览

2026 年 12 月 15 日，MTT S5000 上的 7 个算子共 **435 项测试全部通过**，失败、报错和跳过均为 0。下表按 `results.json` 的分类列出通过数与总数，`—` 表示该分类没有用例。

| 算子 | 精度 | 批次不变性 | 其他 | 合计 |
| --- | ---: | ---: | ---: | ---: |
| `attention` | 24/24 | 11/11 | — | 35/35 |
| `gemm` | 34/34 | 17/17 | — | 51/51 |
| `log_softmax` | 3/3 | 2/2 | — | 5/5 |
| `rmsnorm` | 46/46 | 48/48 | — | 94/94 |
| `rope` | 84/84 | 14/14 | 14/14 | 112/112 |
| `swiglu` | 8/8 | 3/3 | — | 11/11 |
| `topk` | 97/97 | 20/20 | 10/10 | 127/127 |
| **合计** | **296/296** | **115/115** | **24/24** | **435/435** |

批次不变性测试检查批次大小或输入排列变化时，同一样本的输出能否保持逐位一致。精度测试用 FP64 参考结果衡量数值误差，具体数值见下方误差表。

### 已归档的测试报告

仓库相对路径为 `test/rl/slime/tic/kernels/report/run-20261215-164035-uappqea_/`。

- [summary.md](../../../test/rl/slime/tic/kernels/report/run-20261215-164035-uappqea_/summary.md) 汇总测试环境、各算子通过数和误差明细。
- [results.json](../../../test/rl/slime/tic/kernels/report/run-20261215-164035-uappqea_/results.json) 保存分类计数、各用例的输出指标和未通过项。

归档报告记录的版本为 `Megatron-MUSA-Titan@d1221d1`、`RL-Kernel@a7a02ff` 和 `sglang@21d82bcb59`。

### 测试命令

在配置好 [MUSA 测试环境](tic.zh-CN.md#硬件与软件栈) 的机器上，进入 `Megatron-MUSA-Titan` 仓库根目录。以下命令假设 `RL-Kernel` 和 `sglang` 与该仓库同级。将 `MUSA_VISIBLE_DEVICES` 设为要使用的卡号。

```bash
env -u LD_PRELOAD SLIME_DETERMINISM_PATCH=0 MUSA_VISIBLE_DEVICES=0 \
    PYTHONPATH="../sglang/python:../RL-Kernel${PYTHONPATH:+:$PYTHONPATH}" \
    python -m pytest -q -ra test/rl/slime/tic/kernels/ops
```

单独测试某个算子时，将命令末尾的目录换成对应子目录，例如 `test/rl/slime/tic/kernels/ops/rope`。每次运行默认在 `test/rl/slime/tic/kernels/runs/run-<时间戳>-<随机后缀>/` 下生成 `summary.md` 和 `results.json`。可在命令末尾追加 `--report-dir <输出目录>` 指定保存位置。

### 相对 FP64 参考结果的绝对误差

对有可比基线的用例，在相同输入和输出下分别比较平均绝对误差与最大绝对误差。`aligned` 的每项误差都必须小于对应 Megatron 或 SGLang 基线误差的 10 倍。基线误差为 0 时，`aligned` 的误差也必须为 0。

对每种实现，先按测试用例和输出分别计算平均绝对误差和最大绝对误差，再对这两项指标分别取最大值。SwiGLU 的 `sglang` 行采用 masked 实现的结果。

<table>
<thead><tr><th>算子</th><th>实现</th><th>平均绝对误差</th><th>最大绝对误差</th></tr></thead>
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

## 二、下游数据集影响报告

### 测试背景

强化学习中，SGLang 生成回答，Megatron 用相同权重重算所选 token 的 `log_prob`。两侧算子的浮点归约顺序不同，可能使同一输入得到不同结果。RL aligned 方案通过替换 RMSNorm、Attention、RoPE、MoE、log-prob 和 GEMM 等关键路径，减小训练与推理之间的数值偏差。

算子替换可能改变采样结果和每个 token 的计算开销。本轮评测比较替换前后的下游数据集评分、评测耗时和单卡吞吐。

### 实验设计

- 对每个模型固定权重，以 `v2.2.0` 为基线。021-32B 的 TIC 镜像为 `v2.2.0-tic-021.preview6`，Qwen3-30B-A3B 的为 `v2.2.0-tic-qwen3.preview3`。
- 两组均使用四卡 BF16 推理，`TP=4 / DP=4 / EP=4 / PP=1`，DeepEP `low_latency` 和 FA3。
- 使用 EvalScope 评测 AIME25、GPQA-Diamond（GPQA-D）、IFEval 和 LiveCodeBench v5（LCB v5），每题分别采样 64、10、5、8 次。
- 截至 2026 年 12 月 11 日，只纳入已出最终评分的数据集。下表多轮取算术平均值，单轮列实测值。评分与性能分别统计有效轮次。

复现方法见：[SGLang 启动与 EvalScope 下游评测](../../../test/rl/slime/tic/e2e/scripts/README.md)。

### 下游精度结果

IFEval 使用 `mean_prompt_level_strict`，其余三项使用 `mean_acc`。差值为 TIC 评分减去基线评分，沿用原报告的精度，可能与表中舍入后的数值之差略有不同。

| 模型 | 数据集 | TIC（%） | 基线（%） | 差值（百分点） |
| --- | --- | ---: | ---: | ---: |
| 021-32B | AIME25 | 38.56 | 38.68 | -0.113 |
| 021-32B | GPQA-D | 65.07 | 65.39 | -0.323 |
| 021-32B | IFEval | 81.25 | 81.04 | +0.209 |
| 021-32B | LCB v5 | 64.96（单轮） | 65.53 | -0.567 |
| Qwen3-30B-A3B | AIME25 | 71.69 | 71.18 | +0.515 |
| Qwen3-30B-A3B | GPQA-D | 62.53（单轮） | 62.47（单轮） | +0.060 |
| Qwen3-30B-A3B | IFEval | 85.99（单轮） | 85.95（单轮） | +0.040 |
| Qwen3-30B-A3B | LCB v5 | 81.31（单轮） | 80.75（单轮） | +0.560 |

两个模型各项评分与基线相差均不超过 0.57 个百分点，**未观察到一致的评分下降**。

### 下游性能结果

耗时为每个数据集的评测用时（秒），不含服务启动。单卡吞吐为每轮输入和输出 token 总数除以评测耗时及卡数，单位为 `token/s/GPU`。变化均相对基线计算。

| 模型 | 数据集 | TIC 耗时 | 基线耗时 | 耗时变化 | TIC 吞吐 | 基线吞吐 | 吞吐变化 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 021-32B | AIME25 | 3,855.8 | 2,835.9 | +35.96% | 445.43 | 596.38 | -25.31% |
| 021-32B | GPQA-D | 5,778 | 3,375.5 | +71.17% | 288.54 | 490.20 | -41.14% |
| 021-32B | IFEval | 1,184 | 958.3 | +23.55% | 320.58 | 439.94 | -27.13% |
| 021-32B | LCB v5 | 12,514 | 7,918.7 | +58.03% | 356.93 | 560.57 | -36.33% |
| Qwen3-30B-A3B | AIME25 | 25,069.5 | 24,405.0 | +2.72% | 336.09 | 348.32 | -3.51% |
| Qwen3-30B-A3B | GPQA-D | 4,536 | 5,130 | -11.58% | 648.87 | 581.66 | +11.56% |
| Qwen3-30B-A3B | IFEval | 1,448 | 1,497 | -3.27% | 574.53 | 538.12 | +6.77% |
| Qwen3-30B-A3B | LCB v5 | 33,658 | 36,721 | -8.34% | 545.24 | 497.31 | +9.64% |

- **021-32B**：AIME25 同机各 10 轮，token 总数仅减少 1.06%，但耗时增加 35.96%、吞吐下降 25.31%。GPQA-D 的 TIC 完成 token 数由 predictions 的 `model_output.usage` 汇总为 6,668,758；1,980 条回答中 1,970 条带 usage，与同样缺失 10 条 usage 的基线保持相同口径。该值较基线 2 轮均值增加 0.76%，但耗时增加 71.17%、吞吐下降 41.14%。GPQA-D 为跨机对照，性能数据来自 TIC 1 轮和基线 2 轮；IFEval 和 LCB v5 也为跨机对照，性能数据来自 TIC 1 轮和基线 3 轮。
- **Qwen3-30B-A3B**：AIME25 为跨机各 2 轮，但 TIC 并发 64、基线并发 128，不能将耗时和吞吐变化直接归因于 TIC。GPQA-D、IFEval 和 LCB v5 吞吐提高 6.77% 至 11.56%，但均为跨机单轮。

### Qwen3 长序列性能补充

复现方法见：[Qwen3 固定长度性能测试](../../../test/rl/slime/tic/e2e/scripts/README.md#qwen3-固定长度性能测试)。

在固定输入 1,024 token、并发 64 的 `bench_serving` 测试中，Qwen3 完整 TIC 的输出吞吐如下。该测试统计输出 token/s，与上表的 EvalScope `token/s/GPU` 口径不同。

| 输出长度 | 基线 | 完整 TIC | TIC 相对基线 |
| ---: | ---: | ---: | ---: |
| 8K | 1,623.11 | 1,813.74 | +11.74% |
| 16K | 1,525.93 | 1,688.74 | +10.67% |
| 32K | 1,231.30 | 1,216.11 | -1.23% |

32K 场景只回退 FA3 后端文件、保持七个 TIC 开关开启时，吞吐为 `1,346.51 token/s`，相对完整 TIC 提升 10.72%，相对基线提升 9.36%。8K 和 16K 的主要收益来自 masked SwiGLU；32K 的性能变化与 FA3 后端改动相关，但该实验验证的是后端文件整体影响，尚不能归因到单个参数。

### 详细数据

- [下游数据集评测明细](../../../test/rl/slime/tic/e2e/runs/run-20261211/summary.md)：测试环境、镜像、评分、耗时和吞吐明细。
- [Qwen3 长序列性能验证](../../../test/rl/slime/tic/e2e/runs/run-20261216/summary.md)：SwiGLU 双向替换、FA3 回退和分段解码耗时。
