# SGLang 下游评测与性能测试复现方法

下游数据集评测使用 [EvalScope](#发起-evalscope-评测)，固定长度性能测试使用 [SGLang `bench_serving`](#qwen3-固定长度性能测试)。前者统计输入和输出的单卡吞吐，后者统计四卡服务的输出吞吐。请在对应容器内进入本目录执行，脚本不创建或切换容器。启动和评测命令末尾追加 `--dry-run` 可预览命令。

## 启动 SGLang

在 `sh-harbor.mthreads.com/mcctest/training-suite` 对应镜像内执行 [start_sglang.sh](start_sglang.sh)。先核对[镜像 ID](../runs/run-20261211/summary.md#测试环境)，加载镜像自带的 Python 环境，挂载 `/ipfs/models` 并开放四张 MUSA 卡及 DeepEP 所需的 RDMA 设备。每次只启动一组。

| 模型 | 镜像标签 | 启动命令 | 默认端口 |
| --- | --- | --- | ---: |
| 021-32B | `v2.2.0` | `bash start_sglang.sh 021 baseline` | 14426 |
| 021-32B | `v2.2.0-tic-021.preview6` | `bash start_sglang.sh 021 tic` | 14426 |
| Qwen3-30B-A3B | `v2.2.0` | `bash start_sglang.sh qwen3 baseline` | 14425 |
| Qwen3-30B-A3B | `v2.2.0-tic-qwen3.preview3` | `bash start_sglang.sh qwen3 tic` | 14425 |

默认使用 `MUSA_VISIBLE_DEVICES=0,1,2,3` 和 `eth0`。按主机设置 `TP_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME`、`NVSHMEM_HCA_LIST`（可用的非 bond RDMA 端口）和 `MCCL_IB_HCA`。可用 `MODEL_PATH`、`SERVER_PORT`、`DIST_PORT` 覆盖权重路径、服务端口和分布式初始化端口。

## 发起 EvalScope 评测

按[下游评测配置](../runs/run-20261211/summary.md)在 `sh-harbor.mthreads.com/mcctest/infer-test-tool:v0.5-sglang-evalscope-omnidoc-20261022` 内执行 [run_evalscope.py](run_evalscope.py)。模型和组别必须与当前服务一致。示例假定两个容器在同一主机使用 host 网络。也可通过 `--api-url http://<host>:<port>/v1` 指定可访问的服务地址。

- GSM8K 和 AIME25：将 `/ipfs/QA_center_base_path` 挂载到 `/mnt/data/QA_center_base_path`，或用 `--datasets-root` 指定包含 `openai/gsm8k` 和 `MathArena/aime_2025` 的目录。脚本用 PyArrow 将 AIME25 的 `answer` 转为字符串，另存到本轮输出目录。
- GPQA-D、IFEval 和 LiveCodeBench：准备可访问的数据集源或 ModelScope 缓存。IFEval 还需要 `langdetect==1.0.9` 和 NLTK 分词数据。使用原评测离线依赖时，将 `/ipfs/test-tool/deps` 只读挂载到 `/opt/test-tool-deps`。

```bash
export MODELSCOPE_CACHE=/mnt/data/test-tool-cache/modelscope
export NLTK_DATA=/opt/test-tool-deps/nltk_data
python3 -m pip install --no-index --no-deps \
    --find-links /opt/test-tool-deps/langdetect-1.0.9 langdetect==1.0.9
python3 -c 'from nltk.tokenize import word_tokenize; assert word_tokenize("Hello world.")'
```

以 021-32B TIC 为例，确认服务就绪后，在可持久化的输出目录下运行：

```bash
curl -fsS http://127.0.0.1:14426/health
python3 run_evalscope.py 021 tic gsm8k --output /outputs/round-01
python3 run_evalscope.py 021 tic aime25 --output /outputs/round-01
python3 run_evalscope.py 021 tic suite --output /outputs/round-01
```

`gsm8k` 独立运行两轮贪心解码，需逐题比较两份预测中的输入与回答。`suite` 依次执行 `gpqa_diamond`、`ifeval`、`live_code_bench`（`release_v5`），也可直接指定其中一项。`all` 先执行 `aime25`，再执行 `suite`，不含 GSM8K。

```bash
python3 run_evalscope.py qwen3 baseline all --dry-run
python3 run_evalscope.py qwen3 tic all --dry-run
```

下游评测默认并发为 128，只有 Qwen3 TIC 的 AIME25 为 64。做同并发性能对照时，两组显式指定相同的 `--batch-size`。`--repeats` 是每题采样次数，不是评测轮数。复测多轮时更换 `--output`，例如 `round-02` 至 `round-10`。

结果写入 `<输出目录>/<模型>/<组别>/<数据集>/`，已有目录不会覆盖。`timing.json` 保存命令、卡数和本次 EvalScope 进程耗时，不含数据准备和服务启动。核对最终评分报告和回答数后再统计；不能用命令退出码或部分进度代替最终评分。

## Qwen3 固定长度性能测试

按[性能验证报告](../runs/run-20261216/summary.md)分别在 `v2.2.0` 和 `v2.2.0-tic-qwen3.preview3` 内运行。服务端和客户端使用同一推理容器的两个终端。基线与 TIC 依次在同一台空闲的四卡机器上测试，不同时运行 EvalScope。性能模式默认使用 `bond0`、分布式端口 `27425`、CPU 绑核及随机种子 42。

| 输出长度 | 启动参数 | `mem_fraction_static` | `max_total_tokens` |
| --- | --- | ---: | ---: |
| 8K、16K | `--bench-short` | 0.70 | 327,680 |
| 32K | `--bench-long` | 0.88 | 544,768 |

以下以 TIC 为例。复测基线时，在基线镜像中将启动参数 `tic` 和输出目录中的 `tic` 都换成 `baseline`。先在终端一启动服务：

```bash
bash start_sglang.sh qwen3 tic --bench-short
```

在终端二确认服务就绪后，用 [run_bench_serving.py](run_bench_serving.py) 顺序执行 8K 和 16K。默认数据文件为 `/ipfs/models/codex-e005-benchdata-20261203/ShareGPT_V3_unfiltered_cleaned_split.json`，可用 `--dataset` 指定同一文件的其他挂载路径。脚本先核对原始文件的 SHA-256，再以 `random` 模式固定输入 1,024 token、预热 4 条、正式请求 64 条、最大并发 64。

```bash
curl -fsS http://127.0.0.1:14425/get_model_info
python3 run_bench_serving.py 8192  --output /outputs/bench/tic/8192
python3 run_bench_serving.py 16384 --output /outputs/bench/tic/16384
```

32K 测试需要更大的 KV 缓存。在终端一停止短序列服务，换用长序列配置：

```bash
bash start_sglang.sh qwen3 tic --bench-long
```

终端二执行：

```bash
curl -fsS http://127.0.0.1:14425/get_model_info
python3 run_bench_serving.py 32768 --output /outputs/bench/tic/32768
```

每次使用新的输出目录，保留 `client.log` 和 `result.jsonl`。脚本检查 64 条请求是否全部成功、输入输出长度及相邻 token 延迟（ITL）记录是否完整，打印输出吞吐、用时、TPOT、首 token 延迟及每 8K 的平均 ITL。只复核已有结果时无需启动服务：

```bash
python3 run_bench_serving.py 32768 --check /outputs/bench/tic/32768/result.jsonl
```

以上命令复现基线与完整 TIC。单项回退需另行准备对照容器，不由压测脚本修改镜像。例如复测 32K FA3 回退组时，将基线的 `flashattention_backend.py` 只读挂载到 TIC 容器的 `/home/sglang/python/sglang/srt/hardware_backend/musa/attention/flashattention_backend.py`，核对[文件哈希](../runs/run-20261216/summary.md#原始记录位置)，仍用 `tic --bench-long` 启动，另选输出目录。
