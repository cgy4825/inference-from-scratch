---
tags:
  - experiment
  - vllm
  - scheduling
  - chunked-prefill
status: 完成
created: 2026-12-27
---

# 报告十三 · Chunked Prefill 实验（vLLM 0.6.6）+ Tensor Core 的 Roofline 判断

> 西电超算 · gpu_4090 · RTX 4090 · 2026-12-27
> jobs：**154038 (c0 探针) · 154046 (c1 实验)**，都在 gpu05
> 脚本：`c0_vllm66_probe.py/sh`、`c1_chunked_prefill.py/sh`

---

## 0. 一句话

在 vLLM 0.6.6 上让 4 个 decode 请求在跑，然后塞进一个 **4000 token 的长 prompt**：

- **不 chunk**（budget 8192）：prefill 一拍 **377.6 ms**（baseline 16.97 ms → **22.2×** 的尖峰），decode 还停了一拍
- **chunked**（budget 512）：切 8 块，每拍 50.5–54.6 ms → **max = 54.6 ms（3.2×）**；**decode 每拍都有 token**
- 代价：长请求的 **TTFT 395.4 → 436.0 ms（+10.3%）**

**→ TPOT 尖峰 ÷6.9（22.2× → 3.2×），decode stall 1 → 0。**

---

## 1. 设定

| 项 | 值 |
|---|---|
| 环境 | vLLM 0.6.6.post1 · torch 2.5.1+cu124 · triton 3.1.0 · RTX 4090 |
| 模型 | Qwen2.5-7B-Instruct-1M（fp16）|
| max_model_len | 8192 |
| gpu_memory_utilization | 0.85 |
| decode 请求 | 4 个（同一 short prompt，10 token），`max_tokens=48, ignore_eos=True, temperature=0` |
| 长 prompt | **4000 token**，`max_tokens=1` |
| 到达 | decode 的 d0 已经出 5 个 token 后 → `engine.add_request("long", ...)` |
| 记录 | 每一步 `engine.step()` 的 wall time（sync 后）+ 每个请求的 token 数 |

**两种配置（同作业、先后两个进程、同卡）：**

```
nochunk : enable_chunked_prefill=False, max_num_batched_tokens=8192
chunk   : enable_chunked_prefill=True,  max_num_batched_tokens=512
```

---

## 2. 结果

### 2.1 逐 step（节选）

**no-chunk**
```
step  dt_ms   d0..d3  long
  5    17.0    5      -
  6   377.6    6      -      ← 4000 token prefill 一次做完
  7    17.8    -      1      ← long 的首 token；decode 这拍停了
  8    17.0    7      -
```

**chunk**
```
step  dt_ms   d0..d3  long
  5    16.9    5      -
  6    50.5    6      -      ← 8 个 chunk
  7    50.5    7      0
  8    51.4    8      0
  9    52.1    9      0
 10    52.8   10      0
 11    53.9   11      0
 12    54.6   12      0
 13    52.1   13      0
 14    18.1   14      1      ← long 首 token
 15    17.0   15      -
```

### 2.2 汇总

| 指标 | no-chunk | chunk | 变化 |
|---|---:|---:|---:|
| baseline decode 中位 | 16.97 ms | 16.99 ms | 一样 |
| 窗口 max step | **377.59 ms** | **54.63 ms** | **÷6.9** |
| max / baseline | 22.25× | 3.21× | — |
| 窗口 median step | 197.68 ms | 52.07 ms | — |
| 长 prompt TTFT | 395.36 ms | 436.00 ms | +10.3% |
| 窗口内 decode stall 步数 | 1 | **0** | — |
| 总时间 | 1236.8 ms | 1174.5 ms | −5.0% |
| 总 steps | 50 | 49 | — |

（窗口 = 从 add 后第一拍到 long 第一个 token 的那一拍，含两端）

---

## 3. 要注意的 caveats

- **单次运行**、greedy、4 个 decode 请求都用同一个 prompt。
- 两个配置同时改了 `enable_chunked_prefill` **和** `max_num_batched_tokens`（8192 vs 512）——
  这是 chunked prefill 的用法本身（要有 token budget）。不要把它读成「只改 flag」的因果。
- 只是 **vLLM 0.6.6** 的 V0 engine 行为（旧版本）。
- `long_ttft_ms` 含 long 第一个 token 的那一拍（no-chunk 是 377.6 + 17.8；chunk 是 8 个 chunk + 18.1）。
- 没有跑多轮平均、没有测并发长 prompt。

---

## 4. 附：Tensor Core 的 Roofline 判断（同属第 4 项）

**两条已有的对照：**

| kernel | 用的指令 | 同 shape 延迟 |
|---|---|---:|
| Triton v3 `gqa_decode_v3` | `tl.dot`（**Tensor Core**）| **62.6 µs** |
| CUDA v2 `paged_decode_cuda_v2.cu` | **标量 FMA**（无 mma/wmma）| **62.0 µs** |

（B=8, L=4096, Hq=12, Hkv=2, D=128；Triton 源码见 `tut06b_gqa_splitk.py` 的 `tl.dot(q, tl.trans(k))` / `tl.dot(p, v)`；CUDA 源码无 mma/wmma。）

**算一下（B=8, L=4096, Hq=12, Hkv=2, D=128）：**

```
FLOPs   = 4 · B · Hq · L · D = 4·8·12·4096·128 = 201.3 MFLOP
unique KV bytes = 4 · B · Hkv · L · D = 33.55 MB
测到的算力 = 201.3e6 / 62.6e-6 = 3.22 TFLOPS
测到的带宽 = 33.55e6 / 62.6e-6 = 535.7 GB/s
OI = 3.22 TFLOPS / 0.5357 TB/s = 6.0  = Hq / Hkv  ✅
```

**RTX 4090**：HBM 带宽 ~1008 GB/s；FP16 Tensor Core ~330 TFLOPS（dense）
→ ridge point ≈ 330 / 1.008 ≈ **327 FLOP/Byte**
→ **OI = 6，只有 ridge 的 1/55 → 彻底 memory-bound。**

- 内存下限：33.55 MB / 1008 GB/s = **33.3 µs**（我们 62.6 µs → 约 53% 峰值带宽）
- Tensor Core 算力下限：201.3 MFLOP / 330 TFLOPS = **0.61 µs**（比内存下限小 55×）
- 就算用 FP32 CUDA core（~82.6 TFLOPS）也只要 2.4 µs ≪ 33.3 µs

**→ Tensor Core 在这条路上不可能把速度再推过内存墙；「Triton 用 tensor core、CUDA 用标量 FMA，一样快」正是这个结论的实测印证。**
**→ 下一步真要提速，方向是提高带宽利用率（更少的显存访问、更好的 coalescing/split-K），不是换 Tensor Core。**

---

**相关**：Chunked Prefill · Continuous Batching · [报告十二](experiment_report_12_vllm_paged_attention.md) · [报告十](experiment_report_10_end_to_end_qwen.md) · Triton-PagedAttention-Decode
