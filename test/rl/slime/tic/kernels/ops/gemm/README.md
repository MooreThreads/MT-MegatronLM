# GEMM 精度与 batch invariance

## 普通无 bias GEMM

接口统一为 `gemm(A[M,K], B[K,N]) -> C[M,N]`，仅二维普通矩阵乘法。
三个框架入口位于 `kernels/aligned/gemm/`，共用 CPU FP64 golden，并保留 Megatron 与 Triton 对照。

| 入口 | 计算路径 | 输出 |
| --- | --- | --- |
| `kernels/goldens/gemm/gemm.py::gemm` | 实际 BF16 输入转 FP64，FP64 `torch.mm` | FP64，不回转 BF16 |
| `kernels/megatron/gemm/gemm.py::gemm` | Megatron MUSA 普通 Linear 的 `torch.matmul(A, B)` | 输入 dtype |
| `kernels/aligned/gemm/torch_gemm.py::gemm` | `torch.mm(A, B)` | 输入 dtype |
| `kernels/aligned/gemm/te_gemm.py::gemm` | 已安装 TE Linear 的 `general_gemm(weight, A, layout="TN")` | 输入 dtype |
| `kernels/aligned/gemm/sglang_gemm.py::gemm` | 已安装 SGLang 的 `UnquantizedLinearMethod.apply`，保留其 MUSA 选型 | 输入 dtype |
| `kernels/aligned/gemm/gemm.py::gemm` | 本地 Triton `gemm -> matmul_persistent` | 输入 dtype |

TE 和 SGLang 使用连续权重 `[N,K]`。测试的 NT 布局使 `B.t()` 直接得到该权重视图。精度比较覆盖普通 BF16 无 bias 前向。

aligned 的 persistent Triton GEMM 已摘取到 `kernels/aligned/gemm/gemm.py`，
运行时不加载外部源码、不覆盖 aten dispatch、不回退原生 GEMM。
提取来源为 Thinking Machines Lab `batch_invariant_ops` 的
`f22b1fbe534b1fe045080f44a970a441caaf3c4f` 加既有 MUSA 兼容修改；
原文件 SHA256 为 `10a43a5ad63c1f90ff446860bde52a60bc3a35bb7971045bb694e75c3da914dd`。

保留原 kernel 和 launch 配置：BF16 tile 为 `128×128×64`，group size=8，
num_stages=3、num_warps=8，K 归约顺序和输出舍入保持不变。
沿用 Triton 3.2/MUSA 兼容修改：persistent 循环不传 `flatten` 参数，
MUSA 的 `NUM_SMS` 从当前设备的 `multi_processor_count` 读取。

`test_accuracy.py::test_accuracy_random` 对每个实现使用相同 seed=0 的 BF16 数据。
逐用例、逐输出比较相对 CPU FP64 的 `mean_abs_diff` 和 `max_abs_diff`。
两项误差都要求 aligned 严格小于 Megatron 和 SGLang 各自对应误差的 10 倍。
某项基线误差为零时，aligned 的该项误差也必须为零。
Torch 和 TE 仅记录误差。测试同时检查 shape、dtype、device、有限性及输入原始字节。

| case | 范围 |
| --- | --- |
| `random` | M=`9,33,257,1023`；QKV `(K,N)=(2048,5120)`、O `(4096,2048)`、router `(2048,128)`、单专家 gate/up `(2048,1536)`、down `(768,2048)`、LM head `(2048,151936)`；仅 NT 布局 |

共 24 组输入，每组记录 5 个实现的误差，另有 10 个 golden 自检。
精度矩阵仅测 `random`，不测 scalar、odd、ones、zero、cancellation。
NT 表示 A 连续、B 由连续 `[N,K]` 转置得到。
随机数据由 CPU FP32 正态分布乘 0.1 后量化为 BF16；专家项只是单专家普通乘法。
LM head 使用完整输出，FP64 CPU 参考开销较大，不抽样、不自动缩小 shape。

在云端仓库根目录执行。CPU 自检不启动 GPU；运行 MUSA 测试前先检查设备占用：

```bash
python -m pytest tests/ops/gemm/test_accuracy.py --rootdir=. -k 'golden or musa_reference' -v

# 仅收集用例，不运行算子。
python -m pytest tests/ops/gemm/test_accuracy.py::test_accuracy_random --rootdir=. --collect-only -q

# 使用原始 PyTorch dispatch，不预加载替换库。
env -u LD_PRELOAD SLIME_DETERMINISM_PATCH=0 MUSA_VISIBLE_DEVICES=0 \
python -m pytest tests/ops/gemm/test_accuracy.py::test_accuracy_random --rootdir=. -v -ra -s
```

CPU 自检独立用标量 `math.fsum` 检查 FP64 参考，并检查抵消项、输入不变和非法输入。
它不代表 MUSA 精度验收。TE 和 SGLang 用例需要相应框架的 MUSA 安装。
现有目录级 conftest 仍依赖 PyTorch、torch_musa、Triton 和 pytest。

## Batch-invariant

默认仅测试 `aligned`（开启 `TORCH_MUDNN_BATCH_INVARIANT_GEMM=1` / `TE_BATCH_INVARIANT_GEMM=1` 的 muDNN batch-invariant GEMM），使用 BF16 NT 布局。
未开启开关的原生基线（`torch`、`te`、`sglang`）在 batch size 变化时天然不满足 batch-invariant，默认不纳入回归，避免产生预期内的对照组失败；如需手动对照，可通过 `--gemm-invariance-impl {torch,te,sglang,mudnn}` 指定单个实现。

- 重复执行：QKV/O/router 的 M=8、32，以及 router M=512；每组 10 次。
- 分片、padding 和行重排：QKV/O 的 M=32，router 的 M=32、512；8 行分片。
- 6 个投影分别比较 `M=1/8/32/128` 与 `M=512` 的对应前缀行。

每个实现 17 个用例，输出按原始 BF16 字节比较。

```bash
env -u LD_PRELOAD SLIME_DETERMINISM_PATCH=0 MUSA_VISIBLE_DEVICES=0 \
python -m pytest kernels/ops/gemm/test_batch_invariant.py --rootdir=. -v -ra
```
