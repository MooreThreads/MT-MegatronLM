# RL-Align Kernel Test Summary

## Environment & Versions

- **Timestamp**: `2026-12-15T16:43:11+08:00`
- **Python**: `3.12.13`
- **device**: `musa:0 (MTT S5000)`
- **torch**: `2.9.0.post1`
- **torch_musa**: `2.9.0.post1+5d8a1a9`
- **triton**: `3.2.0+musa4.3.10`
- **Repos**: `Megatron-MUSA-Titan@d1221d1`, `RL-Kernel@a7a02ff`, `sglang@21d82bcb59`

## Operator Overview

| Operator | Accuracy | Batch-Invariant |
| --- | ---: | ---: |
| `attention` | PASS (24/24) | PASS (11/11) |
| `gemm` | PASS (34/34) | PASS (17/17) |
| `log_softmax` | PASS (3/3) | PASS (2/2) |
| `rmsnorm` | PASS (46/46) | PASS (48/48) |
| `rope` | PASS (84/84) | PASS (14/14) |
| `swiglu` | PASS (8/8) | PASS (3/3) |
| `topk` | PASS (97/97) | PASS (20/20) |

For each comparable case and output, aligned mean and maximum absolute errors must each be less than 10 times the corresponding Megatron and SGLang errors against FP64. A zero baseline requires zero aligned error.

Each row shows the largest mean and maximum absolute errors across recorded cases and outputs, relative to FP64.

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

## Per-Operator Accuracy Details (mean / max abs diff vs FP64)

### `attention`

| Case | Output | aligned |
| --- | --- | ---: |
| `kvcache Q=[1, 1] KV=[127, 129] p=16` | `lse` | 3.28e-07 / 6.87e-07 |
| `kvcache Q=[1, 1] KV=[127, 129] p=16` | `out` | 2.27e-04 / 1.69e-03 |
| `kvcache Q=[129, 17] KV=[129, 17] p=64` | `lse` | 2.26e-07 / 7.70e-07 |
| `kvcache Q=[129, 17] KV=[129, 17] p=64` | `out` | 3.89e-04 / 9.39e-03 |
| `kvcache Q=[17, 1] KV=[257, 65] p=64` | `lse` | 3.31e-07 / 8.15e-07 |
| `kvcache Q=[17, 1] KV=[257, 65] p=64` | `out` | 1.77e-04 / 2.38e-03 |
| `kvcache Q=[17] KV=[513] p=64` | `lse` | 3.74e-07 / 8.15e-07 |
| `kvcache Q=[17] KV=[513] p=64` | `out` | 1.24e-04 / 9.81e-04 |
| `kvcache Q=[1] KV=[1] p=16` | `lse` | 9.42e-08 / 3.02e-07 |
| `kvcache Q=[1] KV=[1] p=16` | `out` | 0 / 0 |
| `kvcache Q=[65] KV=[255] p=32` | `lse` | 3.39e-07 / 8.72e-07 |
| `kvcache Q=[65] KV=[255] p=32` | `out` | 1.78e-04 / 2.07e-03 |
| `varlen [127]` | `lse` | 1.94e-07 / 7.87e-07 |
| `varlen [127]` | `out` | 3.61e-04 / 7.82e-03 |
| `varlen [128]` | `lse` | 1.93e-07 / 7.61e-07 |
| `varlen [128]` | `out` | 3.61e-04 / 8.02e-03 |
| `varlen [129, 17]` | `lse` | 1.91e-07 / 8.64e-07 |
| `varlen [129, 17]` | `out` | 3.91e-04 / 9.39e-03 |
| `varlen [129]` | `lse` | 1.99e-07 / 7.92e-07 |
| `varlen [129]` | `out` | 3.63e-04 / 8.55e-03 |
| `varlen [17, 129]` | `lse` | 1.90e-07 / 7.93e-07 |
| `varlen [17, 129]` | `out` | 3.89e-04 / 9.39e-03 |
| `varlen [1]` | `lse` | 8.03e-08 / 2.70e-07 |
| `varlen [1]` | `out` | 0 / 0 |
| `varlen [255]` | `lse` | 2.43e-07 / 1.00e-06 |
| `varlen [255]` | `out` | 2.78e-04 / 1.05e-02 |
| `varlen [256]` | `lse` | 2.39e-07 / 1.03e-06 |
| `varlen [256]` | `out` | 2.79e-04 / 8.93e-03 |
| `varlen [257]` | `lse` | 2.41e-07 / 1.02e-06 |
| `varlen [257]` | `out` | 2.78e-04 / 8.04e-03 |
| `varlen [63]` | `lse` | 1.74e-07 / 7.55e-07 |
| `varlen [63]` | `out` | 4.58e-04 / 9.18e-03 |
| `varlen [64]` | `lse` | 1.76e-07 / 6.51e-07 |
| `varlen [64]` | `out` | 4.53e-04 / 8.06e-03 |
| `varlen [65]` | `lse` | 1.71e-07 / 6.28e-07 |
| `varlen [65]` | `out` | 4.51e-04 / 9.63e-03 |

### `gemm`

| Case | Output | aligned | megatron | sglang | te | torch |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `(1023,2048,128) random` | `output` | 5.08e-04 / 3.91e-03 | 5.08e-04 / 3.91e-03 | 5.08e-04 / 3.91e-03 | 5.08e-04 / 3.91e-03 | 5.08e-04 / 3.91e-03 |
| `(1023,2048,151936) random` | `output` | 5.08e-04 / 7.80e-03 | 5.08e-04 / 7.80e-03 | 5.08e-04 / 7.80e-03 | 5.08e-04 / 7.80e-03 | 5.08e-04 / 7.80e-03 |
| `(1023,2048,1536) random` | `output` | 5.08e-04 / 6.72e-03 | 5.08e-04 / 6.72e-03 | 5.08e-04 / 6.72e-03 | 5.08e-04 / 6.72e-03 | 5.08e-04 / 6.72e-03 |
| `(1023,2048,5120) random` | `output` | 5.08e-04 / 7.72e-03 | 5.08e-04 / 7.72e-03 | 5.08e-04 / 7.72e-03 | 5.08e-04 / 7.72e-03 | 5.08e-04 / 7.72e-03 |
| `(1023,4096,2048) random` | `output` | 7.20e-04 / 7.81e-03 | 7.20e-04 / 7.81e-03 | 7.20e-04 / 7.81e-03 | 7.20e-04 / 7.81e-03 | 7.20e-04 / 7.81e-03 |
| `(1023,768,2048) random` | `output` | 3.12e-04 / 3.90e-03 | 3.12e-04 / 3.90e-03 | 3.12e-04 / 3.90e-03 | 3.12e-04 / 3.90e-03 | 3.12e-04 / 3.90e-03 |
| `(257,2048,128) random` | `output` | 5.07e-04 / 3.90e-03 | 5.07e-04 / 3.90e-03 | 5.07e-04 / 3.90e-03 | 5.07e-04 / 3.90e-03 | 5.07e-04 / 3.90e-03 |
| `(257,2048,151936) random` | `output` | 5.09e-04 / 7.80e-03 | 5.09e-04 / 7.80e-03 | 5.09e-04 / 7.80e-03 | 5.09e-04 / 7.80e-03 | 5.09e-04 / 7.80e-03 |
| `(257,2048,1536) random` | `output` | 5.08e-04 / 4.43e-03 | 5.08e-04 / 4.43e-03 | 5.08e-04 / 4.43e-03 | 5.08e-04 / 4.43e-03 | 5.08e-04 / 4.43e-03 |
| `(257,2048,5120) random` | `output` | 5.09e-04 / 6.21e-03 | 5.09e-04 / 6.21e-03 | 5.09e-04 / 6.21e-03 | 5.09e-04 / 6.21e-03 | 5.09e-04 / 6.21e-03 |
| `(257,4096,2048) random` | `output` | 7.20e-04 / 7.81e-03 | 7.20e-04 / 7.81e-03 | 7.20e-04 / 7.81e-03 | 7.20e-04 / 7.81e-03 | 7.20e-04 / 7.81e-03 |
| `(257,768,2048) random` | `output` | 3.11e-04 / 3.87e-03 | 3.11e-04 / 3.87e-03 | 3.11e-04 / 3.87e-03 | 3.11e-04 / 3.87e-03 | 3.11e-04 / 3.87e-03 |
| `(33,2048,128) random` | `output` | 5.09e-04 / 3.81e-03 | 5.09e-04 / 3.81e-03 | 5.09e-04 / 3.81e-03 | 5.09e-04 / 3.81e-03 | 5.09e-04 / 3.81e-03 |
| `(33,2048,151936) random` | `output` | 5.08e-04 / 7.70e-03 | 5.08e-04 / 7.70e-03 | 5.08e-04 / 7.70e-03 | 5.08e-04 / 7.70e-03 | 5.08e-04 / 7.70e-03 |
| `(33,2048,1536) random` | `output` | 5.08e-04 / 3.91e-03 | 5.08e-04 / 3.91e-03 | 5.08e-04 / 3.91e-03 | 5.08e-04 / 3.91e-03 | 5.08e-04 / 3.91e-03 |
| `(33,2048,5120) random` | `output` | 5.09e-04 / 3.91e-03 | 5.09e-04 / 3.91e-03 | 5.09e-04 / 3.91e-03 | 5.09e-04 / 3.91e-03 | 5.09e-04 / 3.91e-03 |
| `(33,4096,2048) random` | `output` | 7.21e-04 / 7.75e-03 | 7.21e-04 / 7.75e-03 | 7.21e-04 / 7.75e-03 | 7.21e-04 / 7.75e-03 | 7.21e-04 / 7.75e-03 |
| `(33,768,2048) random` | `output` | 3.12e-04 / 3.87e-03 | 3.12e-04 / 3.87e-03 | 3.12e-04 / 3.87e-03 | 3.12e-04 / 3.87e-03 | 3.12e-04 / 3.87e-03 |
| `(9,2048,128) random` | `output` | 5.15e-04 / 3.64e-03 | 5.15e-04 / 3.64e-03 | 5.15e-04 / 3.64e-03 | 5.15e-04 / 3.64e-03 | 5.15e-04 / 3.64e-03 |
| `(9,2048,151936) random` | `output` | 5.12e-04 / 7.68e-03 | 5.12e-04 / 7.68e-03 | 5.12e-04 / 7.68e-03 | 5.12e-04 / 7.68e-03 | 5.12e-04 / 7.68e-03 |
| `(9,2048,1536) random` | `output` | 5.15e-04 / 3.90e-03 | 5.15e-04 / 3.90e-03 | 5.15e-04 / 3.90e-03 | 5.15e-04 / 3.90e-03 | 5.15e-04 / 3.90e-03 |
| `(9,2048,5120) random` | `output` | 5.14e-04 / 3.90e-03 | 5.14e-04 / 3.90e-03 | 5.14e-04 / 3.90e-03 | 5.14e-04 / 3.90e-03 | 5.14e-04 / 3.90e-03 |
| `(9,4096,2048) random` | `output` | 7.22e-04 / 7.64e-03 | 7.22e-04 / 7.64e-03 | 7.22e-04 / 7.64e-03 | 7.22e-04 / 7.64e-03 | 7.22e-04 / 7.64e-03 |
| `(9,768,2048) random` | `output` | 3.10e-04 / 1.95e-03 | 3.10e-04 / 1.95e-03 | 3.10e-04 / 1.95e-03 | 3.10e-04 / 1.95e-03 | 3.10e-04 / 1.95e-03 |

### `log_softmax`

| Case | Output | aligned | sglang |
| --- | --- | ---: | ---: |
| `(1, 129280)` | `log_probs` | 6.34e-07 / 1.58e-06 | 6.34e-07 / 1.58e-06 |
| `(3, 1025)` | `log_probs` | 1.89e-07 / 8.11e-07 | 1.89e-07 / 8.11e-07 |
| `(8, 129280)` | `log_probs` | 3.63e-07 / 1.58e-06 | 3.63e-07 / 1.58e-06 |

### `rmsnorm`

| Case | Output | aligned | megatron | sglang |
| --- | --- | ---: | ---: | ---: |
| `fused (1023, 2048)` | `normalized` | 1.22e-03 / 5.83e-02 | 1.22e-03 / 5.83e-02 | 8.77e-04 / 3.11e-02 |
| `fused (1023, 2048)` | `residual_sum` | 1.47e-03 / 1.56e-02 | 1.47e-03 / 1.56e-02 | 1.47e-03 / 1.56e-02 |
| `fused (1023, 2048)` | `rstd` | 3.88e-05 / 1.89e-04 | - | - |
| `fused (257, 2048)` | `normalized` | 1.23e-03 / 4.93e-02 | 1.23e-03 / 4.93e-02 | 8.87e-04 / 3.12e-02 |
| `fused (257, 2048)` | `residual_sum` | 1.48e-03 / 1.56e-02 | 1.48e-03 / 1.56e-02 | 1.48e-03 / 1.56e-02 |
| `fused (257, 2048)` | `rstd` | 4.16e-05 / 2.00e-04 | - | - |
| `fused (33, 2048)` | `normalized` | 1.19e-03 / 5.41e-02 | 1.19e-03 / 5.41e-02 | 8.60e-04 / 1.56e-02 |
| `fused (33, 2048)` | `residual_sum` | 1.48e-03 / 1.56e-02 | 1.48e-03 / 1.56e-02 | 1.48e-03 / 1.56e-02 |
| `fused (33, 2048)` | `rstd` | 3.27e-05 / 8.45e-05 | - | - |
| `fused (9, 2048)` | `normalized` | 1.27e-03 / 4.37e-02 | 1.27e-03 / 4.37e-02 | 9.10e-04 / 2.27e-02 |
| `fused (9, 2048)` | `residual_sum` | 1.49e-03 / 1.56e-02 | 1.49e-03 / 1.56e-02 | 1.49e-03 / 1.56e-02 |
| `fused (9, 2048)` | `rstd` | 3.48e-05 / 6.83e-05 | - | - |
| `rmsnorm (1023, 2048)` | `normalized` | 8.78e-04 / 3.10e-02 | 8.78e-04 / 3.10e-02 | 8.78e-04 / 3.10e-02 |
| `rmsnorm (1023, 2048)` | `rstd` | 3.78e-08 / 1.60e-07 | - | - |
| `rmsnorm (257, 2048)` | `normalized` | 8.84e-04 / 3.01e-02 | 8.84e-04 / 3.01e-02 | 8.84e-04 / 3.01e-02 |
| `rmsnorm (257, 2048)` | `rstd` | 3.77e-08 / 1.46e-07 | - | - |
| `rmsnorm (33, 2048)` | `normalized` | 8.58e-04 / 1.55e-02 | 8.58e-04 / 1.55e-02 | 8.58e-04 / 1.55e-02 |
| `rmsnorm (33, 2048)` | `rstd` | 3.83e-08 / 1.27e-07 | - | - |
| `rmsnorm (9, 2048)` | `normalized` | 9.12e-04 / 1.83e-02 | 9.12e-04 / 1.83e-02 | 9.12e-04 / 1.83e-02 |
| `rmsnorm (9, 2048)` | `rstd` | 5.35e-08 / 1.03e-07 | - | - |

### `rope`

| Case | Output | aligned | megatron | sglang |
| --- | --- | ---: | ---: | ---: |
| `T=1023 high` | `cos` | 1.30e-03 / 3.15e-02 | 1.30e-03 / 3.15e-02 | 8.66e-04 / 9.10e-03 |
| `T=1023 high` | `key` | 2.15e-03 / 1.19e-01 | 2.50e-03 / 1.19e-01 | 1.62e-03 / 3.20e-02 |
| `T=1023 high` | `query` | 2.15e-03 / 1.20e-01 | 2.50e-03 / 1.23e-01 | 1.62e-03 / 4.17e-02 |
| `T=1023 high` | `sin` | 1.30e-03 / 3.14e-02 | 1.30e-03 / 3.14e-02 | 8.67e-04 / 9.04e-03 |
| `T=1023 packed` | `cos` | 4.70e-04 / 1.99e-03 | 4.70e-04 / 1.99e-03 | 4.70e-04 / 1.95e-03 |
| `T=1023 packed` | `key` | 1.05e-03 / 1.67e-02 | 1.26e-03 / 3.21e-02 | 1.05e-03 / 1.67e-02 |
| `T=1023 packed` | `query` | 1.05e-03 / 2.22e-02 | 1.27e-03 / 3.66e-02 | 1.05e-03 / 2.22e-02 |
| `T=1023 packed` | `sin` | 3.42e-04 / 1.98e-03 | 3.42e-04 / 1.98e-03 | 3.42e-04 / 1.95e-03 |
| `T=1023 prefix` | `cos` | 5.01e-04 / 2.00e-03 | 5.01e-04 / 2.00e-03 | 5.01e-04 / 1.97e-03 |
| `T=1023 prefix` | `key` | 1.11e-03 / 1.75e-02 | 1.34e-03 / 3.21e-02 | 1.11e-03 / 1.75e-02 |
| `T=1023 prefix` | `query` | 1.11e-03 / 2.32e-02 | 1.34e-03 / 3.66e-02 | 1.11e-03 / 2.32e-02 |
| `T=1023 prefix` | `sin` | 3.73e-04 / 1.98e-03 | 3.73e-04 / 1.98e-03 | 3.73e-04 / 1.96e-03 |
| `T=1023 random` | `cos` | 1.04e-03 / 3.04e-02 | 1.04e-03 / 3.04e-02 | 8.34e-04 / 8.79e-03 |
| `T=1023 random` | `key` | 1.76e-03 / 1.01e-01 | 2.10e-03 / 9.79e-02 | 1.51e-03 / 2.70e-02 |
| `T=1023 random` | `query` | 1.76e-03 / 1.14e-01 | 2.10e-03 / 1.14e-01 | 1.51e-03 / 3.09e-02 |
| `T=1023 random` | `sin` | 9.18e-04 / 3.03e-02 | 9.18e-04 / 3.03e-02 | 7.09e-04 / 8.27e-03 |
| `T=257 high` | `cos` | 1.31e-03 / 3.15e-02 | 1.31e-03 / 3.15e-02 | 8.66e-04 / 8.61e-03 |
| `T=257 high` | `key` | 2.14e-03 / 1.02e-01 | 2.50e-03 / 1.00e-01 | 1.62e-03 / 3.08e-02 |
| `T=257 high` | `query` | 2.15e-03 / 1.26e-01 | 2.51e-03 / 1.32e-01 | 1.62e-03 / 3.27e-02 |
| `T=257 high` | `sin` | 1.29e-03 / 3.14e-02 | 1.29e-03 / 3.14e-02 | 8.65e-04 / 9.04e-03 |
| `T=257 packed` | `cos` | 4.01e-04 / 1.95e-03 | 4.01e-04 / 1.95e-03 | 4.01e-04 / 1.95e-03 |
| `T=257 packed` | `key` | 9.24e-04 / 2.06e-02 | 1.10e-03 / 1.98e-02 | 9.24e-04 / 2.06e-02 |
| `T=257 packed` | `query` | 9.26e-04 / 1.61e-02 | 1.10e-03 / 2.69e-02 | 9.26e-04 / 1.61e-02 |
| `T=257 packed` | `sin` | 2.77e-04 / 1.95e-03 | 2.77e-04 / 1.95e-03 | 2.77e-04 / 1.95e-03 |
| `T=257 prefix` | `cos` | 4.34e-04 / 1.95e-03 | 4.34e-04 / 1.95e-03 | 4.34e-04 / 1.95e-03 |
| `T=257 prefix` | `key` | 9.89e-04 / 1.39e-02 | 1.18e-03 / 2.43e-02 | 9.89e-04 / 1.39e-02 |
| `T=257 prefix` | `query` | 9.89e-04 / 1.88e-02 | 1.18e-03 / 3.66e-02 | 9.89e-04 / 1.88e-02 |
| `T=257 prefix` | `sin` | 3.07e-04 / 1.96e-03 | 3.07e-04 / 1.96e-03 | 3.07e-04 / 1.95e-03 |
| `T=257 random` | `cos` | 1.05e-03 / 3.04e-02 | 1.05e-03 / 3.04e-02 | 8.41e-04 / 8.79e-03 |
| `T=257 random` | `key` | 1.77e-03 / 6.76e-02 | 2.11e-03 / 6.76e-02 | 1.52e-03 / 2.45e-02 |
| `T=257 random` | `query` | 1.77e-03 / 1.05e-01 | 2.11e-03 / 1.05e-01 | 1.52e-03 / 3.09e-02 |
| `T=257 random` | `sin` | 9.25e-04 / 2.87e-02 | 9.25e-04 / 2.87e-02 | 7.10e-04 / 8.27e-03 |
| `T=33 high` | `cos` | 1.31e-03 / 3.08e-02 | 1.31e-03 / 3.08e-02 | 8.74e-04 / 8.14e-03 |
| `T=33 high` | `key` | 2.15e-03 / 8.78e-02 | 2.52e-03 / 8.48e-02 | 1.60e-03 / 2.40e-02 |
| `T=33 high` | `query` | 2.15e-03 / 1.17e-01 | 2.51e-03 / 1.21e-01 | 1.61e-03 / 2.58e-02 |
| `T=33 high` | `sin` | 1.31e-03 / 2.98e-02 | 1.31e-03 / 2.98e-02 | 8.72e-04 / 7.38e-03 |
| `T=33 packed` | `cos` | 2.97e-04 / 1.95e-03 | 2.97e-04 / 1.95e-03 | 2.97e-04 / 1.95e-03 |
| `T=33 packed` | `key` | 7.01e-04 / 1.26e-02 | 8.15e-04 / 1.96e-02 | 7.01e-04 / 1.26e-02 |
| `T=33 packed` | `query` | 7.13e-04 / 1.44e-02 | 8.40e-04 / 2.11e-02 | 7.13e-04 / 1.44e-02 |
| `T=33 packed` | `sin` | 1.76e-04 / 1.92e-03 | 1.76e-04 / 1.92e-03 | 1.76e-04 / 1.92e-03 |
| `T=33 prefix` | `cos` | 3.33e-04 / 1.95e-03 | 3.33e-04 / 1.95e-03 | 3.33e-04 / 1.95e-03 |
| `T=33 prefix` | `key` | 7.78e-04 / 1.35e-02 | 9.01e-04 / 1.53e-02 | 7.78e-04 / 1.35e-02 |
| `T=33 prefix` | `query` | 7.87e-04 / 1.44e-02 | 9.27e-04 / 1.95e-02 | 7.87e-04 / 1.44e-02 |
| `T=33 prefix` | `sin` | 2.11e-04 / 1.92e-03 | 2.11e-04 / 1.92e-03 | 2.11e-04 / 1.92e-03 |
| `T=33 random` | `cos` | 1.04e-03 / 2.35e-02 | 1.04e-03 / 2.35e-02 | 8.36e-04 / 7.17e-03 |
| `T=33 random` | `key` | 1.76e-03 / 8.46e-02 | 2.12e-03 / 8.46e-02 | 1.50e-03 / 1.70e-02 |
| `T=33 random` | `query` | 1.78e-03 / 1.05e-01 | 2.13e-03 / 1.05e-01 | 1.52e-03 / 2.16e-02 |
| `T=33 random` | `sin` | 9.31e-04 / 2.86e-02 | 9.31e-04 / 2.86e-02 | 7.07e-04 / 8.27e-03 |
| `T=9 high` | `cos` | 1.24e-03 / 2.54e-02 | 1.24e-03 / 2.54e-02 | 9.03e-04 / 8.14e-03 |
| `T=9 high` | `key` | 2.15e-03 / 6.68e-02 | 2.52e-03 / 6.68e-02 | 1.65e-03 / 2.24e-02 |
| `T=9 high` | `query` | 2.15e-03 / 8.47e-02 | 2.51e-03 / 8.47e-02 | 1.65e-03 / 2.89e-02 |
| `T=9 high` | `sin` | 1.41e-03 / 2.98e-02 | 1.41e-03 / 2.98e-02 | 9.32e-04 / 7.05e-03 |
| `T=9 packed` | `cos` | 2.13e-04 / 1.95e-03 | 2.13e-04 / 1.95e-03 | 2.13e-04 / 1.95e-03 |
| `T=9 packed` | `key` | 4.98e-04 / 1.18e-02 | 5.79e-04 / 1.77e-02 | 4.98e-04 / 1.18e-02 |
| `T=9 packed` | `query` | 5.14e-04 / 1.24e-02 | 5.95e-04 / 1.91e-02 | 5.14e-04 / 1.24e-02 |
| `T=9 packed` | `sin` | 1.17e-04 / 1.89e-03 | 1.17e-04 / 1.89e-03 | 1.17e-04 / 1.89e-03 |
| `T=9 prefix` | `cos` | 2.63e-04 / 1.95e-03 | 2.63e-04 / 1.95e-03 | 2.63e-04 / 1.95e-03 |
| `T=9 prefix` | `key` | 6.09e-04 / 1.10e-02 | 7.24e-04 / 1.42e-02 | 6.09e-04 / 1.10e-02 |
| `T=9 prefix` | `query` | 6.25e-04 / 1.22e-02 | 7.32e-04 / 1.95e-02 | 6.25e-04 / 1.22e-02 |
| `T=9 prefix` | `sin` | 1.43e-04 / 1.89e-03 | 1.43e-04 / 1.89e-03 | 1.43e-04 / 1.89e-03 |
| `T=9 random` | `cos` | 1.12e-03 / 2.35e-02 | 1.12e-03 / 2.35e-02 | 8.50e-04 / 6.51e-03 |
| `T=9 random` | `key` | 1.90e-03 / 5.03e-02 | 2.21e-03 / 5.23e-02 | 1.59e-03 / 1.44e-02 |
| `T=9 random` | `query` | 1.86e-03 / 6.88e-02 | 2.23e-03 / 6.88e-02 | 1.55e-03 / 1.97e-02 |
| `T=9 random` | `sin` | 1.01e-03 / 2.70e-02 | 1.01e-03 / 2.70e-02 | 7.54e-04 / 4.70e-03 |

### `swiglu`

| Case | Output | aligned | megatron | sglang_masked | sglang_packed |
| --- | --- | ---: | ---: | ---: | ---: |
| `M=1024` | `output` | 4.50e-04 / 2.59e-02 | 4.50e-04 / 2.59e-02 | 4.50e-04 / 2.59e-02 | 4.50e-04 / 2.59e-02 |
| `M=131072` | `output` | 4.49e-04 / 3.12e-02 | 4.49e-04 / 3.12e-02 | 4.49e-04 / 3.12e-02 | 4.49e-04 / 3.12e-02 |
| `M=32` | `output` | 4.44e-04 / 2.22e-02 | 4.44e-04 / 2.22e-02 | 4.44e-04 / 2.22e-02 | 4.44e-04 / 2.22e-02 |
| `M=4096` | `output` | 4.49e-04 / 3.08e-02 | 4.49e-04 / 3.08e-02 | 4.49e-04 / 3.08e-02 | 4.49e-04 / 3.08e-02 |
| `M=512` | `output` | 4.50e-04 / 2.56e-02 | 4.50e-04 / 2.56e-02 | 4.50e-04 / 2.56e-02 | 4.50e-04 / 2.56e-02 |
| `M=8` | `output` | 4.43e-04 / 1.54e-02 | 4.43e-04 / 1.54e-02 | 4.43e-04 / 1.54e-02 | 4.43e-04 / 1.54e-02 |

### `topk`

| Case | Output | aligned | megatron | sglang |
| --- | --- | ---: | ---: | ---: |
| `(1, 80)` | `probs` | 1.86e-10 / 1.86e-10 | - | - |
| `(1023, 128)` | `weights` | 6.57e-09 / 7.60e-08 | 1.72e-04 / 1.93e-03 (id_mm=415) | 6.99e-09 / 6.13e-08 |
| `(1023, 80)` | `weights` | 2.33e-09 / 4.48e-08 | 7.15e-05 / 8.39e-04 (id_mm=270) | 2.33e-09 / 4.48e-08 |
| `(16384, 80)` | `probs` | 6.05e-10 / 6.51e-08 | - | - |
| `(257, 128)` | `weights` | 6.50e-09 / 6.54e-08 | 1.71e-04 / 1.33e-03 (id_mm=109) | 6.39e-09 / 6.13e-08 |
| `(257, 80)` | `weights` | 2.40e-09 / 4.48e-08 | 7.21e-05 / 6.66e-04 (id_mm=69) | 2.40e-09 / 4.48e-08 |
| `(31, 80)` | `probs` | 5.71e-10 / 6.51e-08 | - | - |
| `(33, 128)` | `weights` | 7.02e-09 / 4.03e-08 | 1.60e-04 / 1.33e-03 (id_mm=19) | 6.80e-09 / 6.13e-08 |
| `(33, 80)` | `probs` | 5.60e-10 / 6.51e-08 | - | - |
| `(33, 80)` | `weights` | 2.92e-09 / 4.48e-08 | 7.58e-05 / 6.66e-04 (id_mm=6) | 2.92e-09 / 4.48e-08 |
| `(4096, 80)` | `probs` | 6.08e-10 / 6.51e-08 | - | - |
| `(9, 128)` | `weights` | 6.55e-09 / 2.52e-08 | 1.64e-04 / 1.33e-03 (id_mm=2) | 7.67e-09 / 6.13e-08 |
| `(9, 80)` | `weights` | 4.05e-09 / 4.48e-08 | 8.79e-05 / 4.38e-04 | 4.05e-09 / 4.48e-08 |

## Failed / Errored / Skipped Cases

None.
