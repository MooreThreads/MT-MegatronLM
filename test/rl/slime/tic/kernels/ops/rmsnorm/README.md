# RMSNorm 精度与 batch-invariant 测试

精度对比和逐位不变性使用独立文件，可分别运行。

| 文件 | 范围 |
| --- | --- |
| `test_accuracy.py` | Megatron、SGLang、aligned 相对 CPU FP64 golden 的误差统计，以及 aligned 输出、残差舍入和接口检查 |
| `test_batch_invariant.py` | aligned 的重复执行、batch、行位置、padding、排列、分片和张量布局不变性 |
| `conftest.py` | MUSA fixture、数据生成、源码路径核验、误差与逐位比较、终端汇总 |

## 精度对比

参考值直接调用本仓库的以下接口，输入放在 **CPU**：

- `kernels/goldens/rmsnorm/rmsnorm.py::rmsnorm`
- `kernels/goldens/rmsnorm/add_rmsnorm.py::add_rmsnorm`

这两个 golden 只接受 BF16 输入、权重和残差，内部使用 FP64 计算，所有返回值
均保留 FP64，包括 normalized、residual_sum、rstd 和 residual_sum_fp32 的参考值。
不在返回前转换到 FP32/BF16；精度比较断言参考值必须是 CPU FP64。
同目录的 `rmsnorm_musa`、`add_rmsnorm_musa` 是独立的 MUSA FP32 实现，不作为 golden。

被测实现均在 MUSA 上运行：

| 实现 | RMSNorm | add + RMSNorm |
| --- | --- | --- |
| megatron | `kernels/megatron/rmsnorm/rmsnorm.py` | `kernels/megatron/rmsnorm/fused_add_rmsnorm.py` |
| sglang | `kernels/sglang/rmsnorm/rmsnorm.py` | `kernels/sglang/rmsnorm/fused_add_rmsnorm.py` |
| aligned | `kernels/aligned/rmsnorm/rmsnorm.py` | `kernels/aligned/rmsnorm/fused_add_rmsnorm.py` |

固定种子在 CPU 生成数据并量化到 BF16，再传到 MUSA。同一用例的三种实现使用
相同输入、残差、权重及 epsilon。每次调用复制输入，隔离 SGLang 的原地更新。
Megatron 的 add + RMSNorm 保留先舍入残差和、再归一化的两步语义，不改写为融合算法。

每个 case 的每个输出先转 CPU FP64，再计算该输出内的绝对误差：

```text
diff = abs(actual.cpu().double() - golden)  # golden 已经是 CPU FP64
mean_abs_diff = diff.mean()  # 仅当前 case、当前输出的元素
max_abs_diff = diff.max()
```

逐用例、逐输出比较相对 CPU FP64 的 `mean_abs_diff` 和 `max_abs_diff`。
两项误差都要求 aligned 严格小于 Megatron 和 SGLang 各自对应误差的 10 倍。
某项基线误差为零时，aligned 的该项误差也必须为零。
三方比较覆盖普通和融合算子的 `normalized`，以及融合算子的 `residual_sum`。
只有 aligned 返回 `rstd`，该输出记录 FP64 误差，并在独立接口测试中按既有容差检查。
测试同时检查输出 shape、dtype、device 和有限性。

精度测试固定 Qwen3-30B-A3B hidden-state RMSNorm 的 `hidden_size=2048`、
`eps=1e-6`，来源为 `/home/dist/projects/RL/rl-align-scripts/qwen3-30B-A3B-2507.sh`
的 `--hidden-size` 和 `--norm-epsilon`。此处不覆盖 Q/K head RMSNorm。
权重只使用固定种子的随机非单位权重，不再参数化 `weight_value`。

| 精度组 | BF16 参数与数据 |
| --- | --- |
| 常规 | `shape=(N,2048)`，`N={9,33,257,1023}`；seed=0；普通 RMSNorm 与 fused 各跑一次 |

共 8 组输入，普通 RMSNorm 和 fused 各 4 组，每组均执行三个实现。
只扫描上述四种行数，hidden size、epsilon 和随机权重模式固定。

## Batch-invariant 与接口检查

`test_batch_invariant.py` 只测试 aligned，保留 FP32/BF16，完全不调用 golden 或
精度容差检查。先检查 shape、dtype 和有限性，再按原始 dtype 的字节比较，要求
零字节差异，不能用浮点数值相等代替。

- 同一输入重复执行 10 次。
- `H={128,2048}`、batch 行数 `{1,7,64,257}`，改变目标行位置和邻居数据。
- 插入 padding、排列后恢复顺序、完整 batch 与分片执行。
- 一维、二维、三维布局，以及非连续输入、残差和权重。

普通算子同时逐字节比较 normalized 和 rstd，fused 比较 normalized、residual_sum 和 rstd。
`test_accuracy.py` 中的 `test_contract_*` 保留 aligned 的接口检查，包括 BF16 提前舍入判别、
输出语义、输入未被修改、独立存储和异常行为。该组内部 FP32 公式与容差仅用于
aligned 接口语义检查，不作为三方精度表的 golden。

## 运行

在云端仓库根目录、已安装适配 MUSA 的 `torch`、`torch_musa`、`triton`、
`sgl_kernel` 和 `pytest` 的 Python 环境中执行：

```bash
cd /home/dist/repos/rl-align-kernerls
# 只输出三方精度对比
python -m pytest tests/ops/rmsnorm/test_accuracy.py -k test_accuracy_regular -q
# 只验证 aligned 的逐位不变性
python -m pytest tests/ops/rmsnorm/test_batch_invariant.py -q
# 只验证 aligned 接口约定
python -m pytest tests/ops/rmsnorm/test_accuracy.py -k test_contract -q
```

运行前检查 GPU 占用，不终止无关任务。缺少 MUSA 或依赖时明确失败，不回退 CPU，
也不以 skip 代替验收。pytest 报告头（`-v` 可见）记录来源路径、SHA256、软件版本与
设备；另行保留 Git 版本和运行日志。本目录不覆盖性能、backward 或端到端训练。
