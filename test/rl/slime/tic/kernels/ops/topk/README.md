# TopK 路由测试

`kernels/aligned/topk/topk.py` 导出 RL-Kernel 的 `rl_engine.backends.musa.moe.topk.topk` 函数。`goldens`、`megatron`、`sglang` 与 `aligned` 各自用同一个 `topk(logits, k)` 入口覆盖两种配置。

| 配置 | BF16 输入 | 权重计算 | 专项检查 |
| --- | --- | --- | --- |
| Top-7 | `[T, 80]` | 全量 softmax 后取 7 项，保留原概率 | `save_full_probs=True` 返回完整概率，与 SGLang 逐字节比较所选权重和 ID，检查行重排、切片、极值和偏移输入 |
| Top-8 | `[T, 128]` | 取 8 项后重新归一化 | 通过 `out=(weights, ids)` 直接测试预分配输出、缓冲区复用、非法参数和批次不变性 |

`test_route_topk.py` 检查 `moe.topk.route_topk` 与统一算子入口对两种配置返回相同的权重和 ID，并检查 Top-7 的 `route_topk_with_aux`。

## 运行

在 Megatron-MUSA-Titan 根目录运行，使用同级目录中的 RL-Kernel 和 SGLang。

```bash
PYTHONPATH=../sglang/python python -m pytest test/rl/slime/tic/kernels/ops/topk -v -ra
```

依赖 PyTorch、torch_musa、MUSA Triton、SGLang MUSA JIT 算子及 pytest。统一报告默认写入 `kernels/runs/run-*/summary.md` 和 `results.json`，可通过 `--report-dir` 指定目录。

## 三方随机精度对比

`test_accuracy.py::test_accuracy_random` 用 seed=0 在 CPU 生成随机数据，量化为 BF16 后将同一份输入传给各实现。两种配置各测 `T={9,33,257,1023}`，共 8 组输入，每组记录 3 个实现的权重误差。

| 实现 | 计算 | 权重 / ID |
| --- | --- | --- |
| golden | CPU FP64 全量 softmax 与稳定排序，Top-8 再归一化 | FP64 / INT64 |
| megatron | 非融合路由，Top-7 对 FP32 概率取 TopK，Top-8 对选中 logits 做 FP32 softmax | BF16 / INT64 |
| sglang | Top-7 调用 `grouped_topk_softmax_tilelang`，Top-8 调用 `topk_softmax` | FP32 / INT32 |
| aligned | RL-Kernel `topk(logits, k)` | FP32 / INT32 |

Megatron 对比取 dense scatter 前的 compact 权重和 ID，范围限于路由选择和概率计算。

Golden 的所有浮点计算和权重输出始终保留 CPU FP64，不先降为 FP32/BF16
再转回 FP64。ID 是离散整数，保留 INT64。相同分数以较小 expert ID 优先；
它是数学参考，不模拟 aligned 旧测试中 FP32 softmax 舍入后新增的平局。
`test_accuracy.py::test_golden_random` 用相同四种 random shape 对照 Python `math.exp/math.fsum`
的独立标量公式，并检查 FP32 往返会改变结果，防止 golden 隐式降精度。

精度统计使用 `abs(actual.cpu().double() - golden_weights)`，按分数排名的
槽位比较，每个 case 独立计算 mean/max。检查 shape、原始 dtype、device、
有限性、非负权重、降序、ID 范围及唯一性和输入字节不变。
逐用例、逐输出比较相对 CPU FP64 的 `mean_abs_diff` 和 `max_abs_diff`。
两项误差都要求 aligned 严格小于 Megatron 和 SGLang 各自对应误差的 10 倍。
某项基线误差为零时，aligned 的该项误差也必须为零。

随机 BF16 数据本身也会有平局，Megatron `torch.topk` 的选择规则保持原样。
ID 不作浮点误差统计，在表格前独立记录：

- `ID slot mismatches`：与 golden 同一 TopK 槽位的 ID 不一致数量。
- `ID set-mismatch rows`：忽略顺序后，所选 expert 集合不同的行数。

不通过重排或替换输出隐藏 ID 差异，也不以权重误差小宣称路由完全一致。
本组不要求 ID 全等；既有 aligned 严格 ID/逐字节不变性判据保持独立。

## Top-8 精度与不变性

在 CPU 上用固定随机种子生成 BF16 数据，将相同数据送到 MUSA 执行被测算子。
独立参考使用 PyTorch：

```text
scores = softmax(FP32(logits), dim=-1)
ids = stable_argsort(scores, descending=True)[:, :8]
selected = gather(scores, ids)
weights = selected / sum(selected, dim=-1)
```

稳定排序按分数降序、相同分数下 expert ID 升序处理。
必须先对完整 128 项计算 FP32 softmax，再选择 Top8；近零和下溢会产生额外的
FP32 分数平局，直接对 logits 做 TopK 可能得到不同 ID。
专门的测试先确认构造样例能区分两种语义，再检查输出。

- ID：与参考值精确一致，不使用数值容差。
- 权重：与 FP32 参考值比较，`atol=2e-6, rtol=2e-5`。
- 权重的第二参考：按已经验证的 ID 取 BF16 logits，转 FP64 后计算八项 softmax，
  使用同一容差交叉检查归一化结果；它不作为 FP32 分数平局的 ID 判据。
- 检查 shape、dtype、device、权重有限且非负、降序、ID 范围与唯一性。
- 权重和检查 `atol=2e-6, rtol=0`，输入必须保持原始字节不变。
- 不变性检查将输出转 CPU 连续存储，按原始字节比较，要求零字节差异。

不同实现可能使用不同的指数函数与浮点归约顺序；独立参考的精度检查不宣称
与 PyTorch 或 SGLang 的权重逐位一致。

## 测试矩阵

| 测试组 | 覆盖 |
| --- | --- |
| 常规精度 | `T={0,1,8,16,31,32,33,128,512,1024,4095,4096,4097,131072}`；seed=0、2231 |
| 特殊输入 | `T={33,4097}`；全零、正负零、重复值、近零、下溢、大动态范围、BF16 有限极值、两个高分专家其余下溢；随机构造 seed=29/2231 |
| 精确压缩边界 | `T={33,4097}`；7 项为 0、1 项为 gap，其余为 -128；`gap={2.75,2.765625,2.78125,2.796875,4}` |
| softmax 新增平局 | 近零与下溢构造，确认 score 排序和 logit 排序不同；同时检查解析得到的期望 ID |
| 重复执行 | `T={33,4097}`，seed=31，10 次执行 |
| batch 与位置 | `T={1,8,32,33,128,4095,4096,4097,131072}`；同一行置于首部、中部、尾部；probe seed=37，邻居 seed=41+位置 |
| 快速/回退行混合 | `T={33,4097,8193}`；随机行、回退行、近零行，分别置于随机和回退密集背景 |
| 排列、padding、分块 | 131 行混合数据；随机重排、加入 4097 行回退 padding；按 `{3,7,16,33,64}` 行分块；seed=47/53/59 |
| 缓冲区边界与复用 | `T={33,4097}`，连续但 storage offset=1 的输入/输出；首尾哨兵、预分配输出复用、seed=61/67 |
| 参数错误 | 输入 dtype/rank/expert 数错误；输出 shape/dtype 错误；非连续输入/输出；CPU weight；公共入口拒绝 `rows`、`warps` 和 `score_order` 参数 |

有效 dtype 仅测试 BF16 输入；FP32 logits 等只用于确认错误参数被拒绝。
NaN/Inf 输入、缓冲区重叠不在接口允许范围内，不构造为正常精度样例。

失败信息包含测试参数、最大权重误差、超差数量及首个差异位置；
严格比较额外报告字节不匹配数。

## 参考来源

参考 RL-Kernel 提交 `49941801f942428fd52ac5b66a1b0c070418724e`：

- [RMSNorm 测试](https://github.com/RL-Align/RL-Kernel/blob/49941801f942428fd52ac5b66a1b0c070418724e/tests/ops/norm/test_rms_norm.py)：独立参考、精度与不变性分开判定、dtype 和输入保护检查。
- [Sampling 测试](https://github.com/RL-Align/RL-Kernel/blob/49941801f942428fd52ac5b66a1b0c070418724e/tests/ops/sampling/test_complete_sampling.py)：平局边界、分块和 padding 检查。

Sampling 的 TopK mask 会保留边界上的全部平局项；本算子固定输出 8 个 ID，
因此只借鉴测试思路，不直接复用其选择判据。特殊数值与压缩边界样例也参考了
operator-lab 原 TopK 验收覆盖，测试运行不依赖该目录。
