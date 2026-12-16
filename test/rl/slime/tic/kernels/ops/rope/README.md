# RoPE 精度测试

精度报告、golden 自检与接口检查归入精度文件，逐位不变性独立运行：

| 文件 | 范围 |
| --- | --- |
| `test_accuracy.py` | 三方 BF16 误差报告、CPU FP64 golden 自检，以及 aligned FP32/BF16 cache、前向与接口检查 |
| `test_batch_invariant.py` | aligned cache 重复构建、batch 位置、重复执行、排列及分片不变性 |
| `conftest.py` | MUSA fixture、实现/cache 加载、源码核验与 Markdown 误差报告 |

## 三方精度报告

独立参考为 `kernels/goldens/rope/rope.py::rope`。Q/K 输入必须为 CPU BF16
`[T,H,D]`，内部从 inverse frequency、角度、cos/sin 到旋转均使用 **CPU FP64**。
Q/K 输出保持 FP64；`return_aux=True` 还返回参与参考计算的 FP64 cos/sin。
不复用被测 cache，不在计算中途或返回前转换到 FP32/BF16。

| 实现 | 路径 | Cache 与旋转语义 |
| --- | --- | --- |
| megatron | `kernels/megatron/rope/rope.py` | MUSA FP32 pow/outer/cos/sin，cache 转 BF16；eager BF16 乘法和加法逐次舍入 |
| sglang | `kernels/sglang/rope/rope.py` | CPU FP32 pow/einsum/cos/sin，CPU 转 BF16 后搬到 MUSA；Inductor `torch.compile(dynamic=True)` 旋转 |
| aligned | `kernels/aligned/rope/` | 既有 Megatron MUSA cache 与 paired Triton 旋转，保持原 kernel 不变 |

Megatron 提取 CP=1、非融合、Neox、mscale=1 的路径。原生在 apply 阶段计算
sin/cos；本测试接口将计算提前并打包为 `[cos,sin]`，旋转保留原生 eager 算式。
SGLang 提取 `rl_on_policy_target=None`、初始化默认设备为 CPU 的 MUSA 路径，
显式固定 CPU 初始化，避免全局 server/default-device 状态影响测试。
这里的 SGLang 不是本地 aligned Triton 或训练工程的 monkey patch。
这两个独立提取接口仅用于全维 `[T,H,128]`、有效 positions 的对比；
不声称覆盖原框架的全部 RoPE 配置、CP、scaling 或 fused dispatch。

来源为 `/home/dist/projects/RL/qwen3/` 下的当前源码，提取时两端 SHA256 已核对：

| 相对来源路径 | SHA256 |
| --- | --- |
| `Megatron-LM/megatron/core/models/common/embeddings/rotary_pos_embedding.py` | `6a484b7542b9df02b7fbfc1432611a538e56c8b5cffabe789082f8967ee9a1cd` |
| `Megatron-LM/megatron/core/models/common/embeddings/rope_utils.py` | `7c4d7422c8520e49c87d63ca395cc2e5e04f906b3d1d842ebf8629211d13f7b5` |
| `sglang/python/sglang/srt/layers/rotary_embedding.py` | `eb82f91060ece4ec01edd20812683ad301dfb3dcc0d0a4ee12ecbbe249ce3c18` |

固定 Qwen3-30B-A3B 的 Q/K heads=`32/4`、head_dim=`128`、base=`1e7`、
Neox 全维旋转，cache 容量 `262400`。heads、head_dim、base 对应
`/home/dist/projects/RL/rl-align-scripts/qwen3-30B-A3B-2507.sh`；
cache 容量沿用本仓库 RoPE 的既有测试配置。

- T 为 `9,33,257,1023`；seed=0，在 CPU 生成随机 Q/K 后量化为 BF16。
- `prefix` 为 `0..T-1`；`packed` 为长度 `T//3` 和 `T-T//3` 的两段序列，各自从 0 开始。
- `high` 为 `262400-T..262399`，覆盖高位置的频率误差。
- `random` 使用独立的 CPU 随机数生成器、固定 seed=0，在 `[0,262400)` 内均匀有放回采样
  T 个 int64 位置；不排序、不去重，不影响 Q/K 的生成。
- 每个 case 的三种实现使用相同 Q/K 和 positions，但各自构建 cache。

共 16 组输入，每组执行三个实现，各自记录 `cos`、`sin`、`query` 和 `key`，共 192 条记录。
Q/K 误差包含各实现自身的 cache 误差。测试同时检查 shape、BF16 dtype、MUSA device 和有限性。

逐用例、逐输出比较相对 CPU FP64 的 `mean_abs_diff` 和 `max_abs_diff`。
两项误差都要求 aligned 严格小于 Megatron 和 SGLang 各自对应误差的 10 倍。
某项基线误差为零时，aligned 的该项误差也必须为零。

报告默认写入 `kernels/runs/run-*/summary.md` 和 `results.json`，按 T 和 positions 模式记录各输出误差。
不执行 backward，也不将 cache 对比当作梯度验收。

## 运行

在云端对应 checkout 中执行：

```bash
python -m pytest tests/ops/rope/test_accuracy.py -k golden -q
python -m pytest tests/ops/rope --collect-only -q
# 以下两项会运行 MUSA 工作负载，运行前检查设备占用：
python -m pytest tests/ops/rope/test_accuracy.py -k 'not golden' -v
# 只运行 random 模式下的 4 组三方精度用例。
python -m pytest tests/ops/rope/test_accuracy.py -k 'test_accuracy_rope and random' -v
python -m pytest tests/ops/rope/test_batch_invariant.py -v
```

golden 自检仅在云端 CPU 执行，不代替 MUSA 验收。其他数值用例在 MUSA 执行，
覆盖 FP32/BF16。测试直接导入本仓库 `kernels/aligned/rope/` 和上述独立实现，
核对源码路径，并输出软件版本与源码 SHA256；缺少设备或依赖时失败，不以跳过代替通过。

## 原有 aligned 检查方法

cache 与旋转分别验证。cache 使用独立展开的 Megatron MUSA 路径作为逐位参照：
生成 FP32 频率、复制到完整 rotary dimension、在原 apply 布局计算 sin/cos、转换 dtype，
最后取半维打包。另以 CPU FP64 公式检查低位置的数学正确性；跨设备比较只使用容差。

旋转参考直接使用被测 MUSA cache 的相同行，在 CPU 上显式执行 FP32 的两次乘法和
加/减，最后转换一次目标 dtype。要求输出原始字节一致；同时与未转换的 FP32 参考做精度检查：
FP32 `atol=rtol=2e-5`，BF16 `atol=rtol=2e-2`。
不以 Megatron eager BF16 中间乘法舍入后的输出作为 paired Triton 的逐位参照。
本节 CPU FP32 公式只检查 aligned 的运算语义，不是三方精度报告的 FP64 golden。

不变性比较将 tensor 转 CPU 连续布局后按原始字节检查，覆盖零差异和正负零位模式。
测试不测性能，不验证 backward。非连续输入按当前接口拒绝，不隐式复制。

## 测试矩阵

默认 `base=1e7`、`d=128`、cache `[262400,128]`、Q/K heads `32/4`，两种 dtype 均运行。
各组独立参数化，不跨组做笛卡尔积。

| 测试组 | 参数 | 判定 |
| --- | --- | --- |
| Megatron cache 一致性 | 容量 `1,17,262400` | shape/device/dtype、有限性、原始字节一致 |
| Cache 数学参考 | 位置 `0..17`，CPU FP64 公式 | FP32 容差 `2e-6`，BF16 容差 `4e-3` |
| Cache 重复执行 | 完整容量，检查 position 0 | 重复构建字节一致；首行 cos=1、sin=0 |
| 前向精度 | `T=8,32,512,1024,4096,16384`，位置位于 cache 尾部，seed=0 | 独立公式、一次舍入后字节一致、输入/cache 不变、输出独立存储 |
| 尾部 mask 与 head 数 | `T=1,7,31,33,129` × heads=`1/1,5/3`，seed=1 | 参考一致，2D 展平与 3D 输出一致 |
| Batch 不变性 | `T=8,32,33,512,16384`；目标位于首/中/尾，position=262399；seed=2/3/4 | 同一行跨 batch、相邻数据、分块策略的结果逐位一致 |
| 重复、排列、分片 | T=129，重复 10 次；分片 `8/32/89`，位置重复并重置，seed=5/6 | 逐位一致 |
| 旋转方向 | cos=0、sin=1，seed=7 | 确认前后半维 Neox 方向 |
| 接口约定 | shape/cache shape、dtype、positions dtype、非连续、requires_grad；非法 cache 容量/d/base/device | 按接口抛出异常 |

测试只生成有效 positions，不向 kernel 传入越界索引；范围由调用方保证。
