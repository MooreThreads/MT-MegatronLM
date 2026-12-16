# SwiGLU 精度与不变性

在云端仓库根运行 `MUSA_VISIBLE_DEVICES=1 python3 -m pytest -q tests/ops/swiglu`。需要 MUSA 软件栈以及当前安装的 Megatron Core 和 SGLang。

CPU FP64 golden 直接用实际输入计算 `gate * sigmoid(gate) * up`，可选逐行乘权重，输出保留 FP64。Megatron 提取 5be962670 的 `swiglu`、`weighted_swiglu` 前向并保留 jit_fuser。SGLang 提取 84dd1f17f 的 MUSA packed 和 masked 调用，复用已安装 JIT 后端。aligned 使用仓库内的 masked 实现。

六档有效行数 M 为 8、32、512、1024、4096、131072，16 experts、I=768。四条路径使用相同的有效 BF16 输入，Megatron 使用全 1 BF16 权重。
逐用例、逐输出比较相对 CPU FP64 的 `mean_abs_diff` 和 `max_abs_diff`。
两项误差都要求 aligned 严格小于 Megatron 和 SGLang 各自对应误差的 10 倍。
某项基线误差为零时，aligned 的该项误差也必须为零。
SGLang packed 和 masked 分别参与比较。另测非单位 FP32 权重的 Megatron 原始 dtype 字节及 FP64 精度。

aligned 的 batch invariance 使用原始 BF16 字节比较，覆盖重复调用、expert 与有效行重排、分块、空 expert、未写 padding、容量 8192 及通用容量。另测 int64 mask 和 I=769 的 Triton fallback。
