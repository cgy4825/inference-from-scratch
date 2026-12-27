---
tags:
  - experiment
  - triton
  - hpc
  - end-to-end
status: 完成
created: 2026-12-25
---

# 报告十 · 端到端：Qwen2.5-7B 上接入 PagedAttention decode kernel

> 西电超算 · gpu_4090 · RTX 4090 · 2026-12-25（A4 于 12-27 补）
> jobs：**150874 (A0) · 150888 (A1) · 150897 (A2) · 150900 (A3) · 153949 (A4 并发)**，全部在 gpu06（A4 在 gpu04）
> 代码 `D:\ds\hpc\a0_probe.py` → `a4_batched_e2e.py`

---

## 0. 一句话

把 Triton 写的 paged decode kernel 接进真实的 Qwen2.5-7B 推理循环：

- **正确性**：prefill logits `max abs diff = 0.000e+00`，贪心 token **17/17 完全一致**（贯穿所有上下文长度）
- **上下文越长收益越大**：L=4096 −3.1% · 8192 −5.4% · 16384 −9.7% · **32768 −17.0%**
  （TPOT 24.10 → **20.00 ms**）
- 短上下文（≤1024）几乎没差别 → 被 **15.28 GB 权重读取**卡住（18 ms ≈ 849 GB/s）

---

## 1. 设定

| 项 | 值 |
|---|---|
| 模型 | Qwen2.5-7B-Instruct-1M（`Qwen2ForCausalLM`）|
| 架构 | hidden 3584 · 28 layers · Hq 28 · Hkv 4（**G=7**）· D 128 · vocab 152064 |
| 权重 | fp16 · 7.616 B 参数 · **15.28 GB** |
| 精度转换 | 原 bf16 → fp16 |
| transformers | **4.57.6**（5.x 要 torch≥2.6 → 降级）|
| torch / triton | 2.5.1 / 3.1.0 |
| GPU | RTX 4090 24GB（gpu06）|
| baseline | HF sdpa（`attn_implementation="sdpa"`）· `DynamicCache` |
| ours | 自写 Qwen2 decode loop + paged KV + `gqa_decode_v3`（Triton）|
| KV block | Bs=32；`block_table = arange(max_blocks)`；`seq_lens` int32 |

---

## 2. A0 侦察（150874）

- 初始：**transformers / safetensors / tokenizers 全无**；`linux.xidian.edu.cn` pip 镜像 **timeout**
- **tuna 源可用（HTTP 200）** → `pip install --user -i https://pypi.tuna.tsinghua.edu.cn/simple`
- 装了 transformers **5.27.1** → 它要 torch ≥ 2.6（env 只有 2.5.1）→ `[transformers] Disabling PyTorch…`
- **降级：transformers 4.57.6 + huggingface_hub 0.36.2 + tokenizers 0.22.2 → OK**
- 模型在 `~/jhshares/PublicShareGroup/jhadmin_internal/JH_models/Qwen/Qwen2.5-7B-Instruct-1M`
  （共享模型库**没有** Qwen2.5-1.5B；有 Qwen2.5-7B / Qwen3-8B / Qwen2.5-VL-3B 等）
- GPU free 23.1 GiB

---

## 3. A1 baseline（150888）

| 指标 | 值 |
|---|---:|
| from_pretrained（cpu）| 40.2 s |
| to(cuda) | 2.6 s |
| 参数 / 显存 | 7.616 B / 15.28 GB |
| attn impl | sdpa |
| prompt tokens | 28 |
| **TTFT（prefill 28）** | **20.8 ms** |
| **TPOT median** | **17.99 ms**（min 17.91；max 112.31 是首步冷启动）|
| tok/s | 55.6 |
| prefill L=128 / 512 / 1024 | 24.2 / 53.3 / 106.6 ms |

> 15.28 GB ÷ 17.99 ms ≈ **849 GB/s**（标称 1008 的 84%）→ decode 被**权重读取带宽**卡住。

---

## 4. A2 自写 loop 的正确性（150897）

**`our_prefill`**（复用 HF 的 modules）：

```
embed → 28 × ( input_layernorm → q/k/v_proj → RoPE → 写 paged cache →
               torch SDPA(is_causal) → o_proj → MLP )
      → norm → lm_head
```

**`our_decode_step`**：

```
新 token → embed → 28 × ( input_layernorm → q/k/v_proj → RoPE →
       k_caches[i][blk,off] = k ; v_caches[i][blk,off] = v      ← 写进 paged
       → gqa_decode_v3(q, k_cache[i], v_cache[i], block_table, seq_lens, Bs=32)
       → o_proj → MLP )
     → norm → lm_head → argmax
```

**paged cache**：per-layer `(num_blocks, Bs=32, Hkv=4, D=128)` fp16；
`block_table = arange(max_blocks)` int32；`seq_lens` int32；`num_splits=1`（短上下文）。

### 对拍结果

| 检查 | 结果 |
|---|---|
| prefill last-token logits `max abs diff` | **0.000e+00** |
| top1 | HF 47 = ours 47 ✅ |
| 16 个贪心 token | **16/16 相同** ✅ |

### 同作业计时（P=28）

| | prefill | TPOT median | mean | min |
|---|---:|---:|---:|---:|
| HF sdpa | 20.3 ms | 17.96 ms | 17.95 | 17.90 |
| ours v3 | 20.2 ms | **17.74 ms** | 17.77 | 17.70 |

**TPOT ratio ours/HF = 0.988× → 略快 1.2%。**

---

## 5. A3 上下文长度 sweep（150900）

### 5.1 kernel-only sweep（B=1, 1 layer, 随机 KV；µs）

| L | S=1 | S=4 | S=8 | S=16 | S=32 | best |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 25.9 | 18.0 | **15.7** | 17.1 | 17.2 | S=8 |
| 4096 | 84.3 | 34.5 | 27.6 | **25.4** | 26.7 | S=16 |
| 8192 | 164.1 | 56.5 | 42.4 | **37.6** | 38.7 | S=16 |
| 16384 | 322.5 | 98.4 | 69.2 | **63.2** | 63.9 | S=16 |
| 32768 | 640.4 | 184.7 | 121.9 | **112.0** | 112.3 | S=16 |

**→ B=1 时 grid = Hkv·S = 4S；S=1 只有 4 个 program → split-K 必需。**
**→ 32768：640.4 → 112.0 µs（5.7×）；4096：84.3 → 25.4（3.3×）**

### 5.2 end-to-end（同作业）

| L | HF prefill ms | HF TPOT ms | our prefill | our TPOT | ours/HF | token match | S |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 655.2* | 18.07 | 24.2 | 18.00 | 0.996 | 17/17 | 8 |
| 512 | 51.3 | 18.12 | 52.8 | 18.04 | 0.995 | 17/17 | 8 |
| 1024 | 101.4 | 18.20 | 103.5 | 18.09 | 0.994 | 17/17 | 8 |
| 2048 | 195.9 | 18.39 | 203.0 | 18.17 | 0.988 | 17/17 | 8 |
| 4096 | 404.9 | 18.87 | 416.5 | 18.28 | **0.969** | 17/17 | 16 |
| 8192 | 872.7 | 19.57 | 896.7 | 18.52 | **0.947** | 17/17 | 16 |
| 16384 | 2463.0 | 21.04 | 2514.4 | 19.00 | **0.903** | 17/17 | 16 |
| 32768 | 5655.3 | 24.10 | 6013.3 | **20.00** | **0.830** | 17/17 | 16 |

\* L=128 的 HF prefill 655.2 ms 是**首次调用的异常**（A1 的 L=16 同样有 82.5 ms 异常）→ 忽略。

### 5.3 收益（相对 HF）

| L | HF → ours（TPOT）| 相对 |
|---:|---|---:|
| 2048 | 18.39 → 18.17 | −1.2% |
| 4096 | 18.87 → 18.28 | −3.1% |
| 8192 | 19.57 → 18.52 | −5.4% |
| 16384 | 21.04 → 19.00 | −9.7% |
| **32768** | **24.10 → 20.00** | **−17.0%** |

**token match 全程 17/17（每个 L 都比了）→ 数值一致**

---

## 5.5 A4 端到端并发（2026-12-27，job 153949，gpu04）

**Qwen2.5-7B · prompt L=1024 · decode 16 步 · B ∈ {1,4,8,16}**
`our_prefill_batched` / `our_decode_batched`（paged KV, block_table (B,max_blocks), `gqa_decode_v3` num_splits=4）
vs HF sdpa + DynamicCache（batched）。

| B | HF TTFT | ours TTFT | HF TPOT | ours TPOT | HF tok/s | ours tok/s | peak HF / ours | tok match |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | 130.2 | 107.8 | 18.26 | 18.36 | 54.8 | 54.5 | 15.49 / 15.55 | 1/1 |
| 4 | 388.6 | 395.9 | 19.55 | 19.05 | 204.6 | 210.0 | 16.10 / 16.22 | 4/4 |
| 8 | 798.3 | 804.4 | 20.40 | 19.45 | 392.3 | 411.3 | 16.92 / 17.15 | 8/8 |
| 16 | 2138.7 | 2148.7 | 21.97 | **20.29** | 728.3 | **788.5** | 18.56 / 19.07 | 16/16 |

- **正确性**：B=4 prefill last logits `max abs diff 0.000e+00`，first-token top1 相同；每个 B 最后一 step token 全对
- **吞吐**：ours 54.5 → 210.0 → 411.3 → **788.5 tok/s**（B=1→16 的 14.5×）；
  相对 HF：B=4 **+2.6%** · B=8 **+4.8%** · B=16 **+8.3%**
- **TPOT** 随 B 上升（HF 18.26→21.97；ours 18.36→20.29），**ours 涨得慢** → B≥4 全线领先（B=16 **−7.6%**）
- **TTFT** 持平（+1–2%）；**B=1 的 HF TTFT 130.2 是冷启动异常**（A3 L=1024 = 101.4）
- peak 显存 ours 略高 ≈0.5 GB（多一份 paged cache）

---

## 5.6 A5 混合 prefill + CUDA v2 decode（2026-12-27，job 154030，gpu05）

**两件事**：
1. prefill 改用 HF（快）→ 把 DynamicCache 的每层 K/V 写进 paged cache（`hf_prefill_to_paged`）
2. decode 换成 **CUDA v2**（cp.async 版，ctypes 调 `libpaged_cuda_v2.so`）

**正确性**：B=2, L=1024 → hybrid prefill + CUDA v2 decode vs HF sdpa → **16/16 token 一致 PASS**
（layer0 K shape (2,4,1024,128)）

**L=1024 并发 sweep（hybrid+cuda_v2 vs Triton our_prefill+gqa_decode_v3）**

| B | HFpre | tri_pre | hyb_TPOT | tri_TPOT | hyb tok/s | tri tok/s | match | peak |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | 99.4 | 105.2 | 18.22 | 18.12 | 54.9 | 55.2 | 1/1 | 15.59 |
| 4 | 382.5 | 389.9 | 18.93 | 18.95 | 211.4 | 211.1 | 4/4 | 16.36 |
| 8 | 789.8 | 788.1 | 19.11 | 19.31 | 418.6 | 414.2 | 8/8 | 17.42 |
| 16 | 2137.6 | 2142.4 | **20.03** | **20.13** | **798.9** | **794.9** | 16/16 | 19.62 |

- **hybrid 的 TTFT ≈ HF 的 prefill 时间**（B=1 99.4 ≈ A3 的 HF 101.4）
- TPOT：CUDA v2 与 Triton 的差 ≤1%（B=16：20.03 vs 20.13）
- 吞吐：798.9 vs 794.9（B=16，+0.5%）

**L=32768 B=1**：hybrid（HF prefill + convert）**5595.9 ms** vs triton our_prefill 6321.7 ms → **0.885×**
→ A3 的「prefill +6.3% 回退」消掉了（hybrid ≈ HF 的 prefill 时间，比 triton 快 11.5%）。

> ⚠️ 本次打印的 `conv` 列（77 / 335 / 702 / 1974 / 5126 ms）**不可引用**：
> `t_c` 之前没 synchronize，转换循环里的 `.item()` 又触发同步 → 把「等 prefill」算进去了。
> **`HFpre` 是同步后测的总时间，可信。**

---

## 6. 分析

- **18 ms 的底色 = 权重带宽**：15.28 GB / 18 ms ≈ 849 GB/s。
  → 短上下文的 TPOT 被 weight streaming 卡死；attention 占比小 → 换 kernel 的收益被 **Amdahl** 压住。
- **上下文变长 → attention 占比上升**：
  - 32K 时 KV = 2·28·4·32768·128·2 = **1.88 GB / token**
  - 我们的 per-layer kernel：112.0 µs × 28 层 = **3.14 ms**
  - HF 24.10 − ours 20.00 = **4.10 ms**（≈ attention 时间）→ 对得上
- **Amdahl**：32K 省 17% → TPOT **1.20×** 端到端加速（24.10 → 20.00 ms）
- **prefill 略慢**：32K 时 6013 vs 5655 ms（**+6.3%**）→ ours prefill 走逐层 Python + SDPA，
  没走 HF 的优化 prefill 路径。**实用组合：prefill 用 HF，decode 用我们的 kernel。**
- **split-K 对 B=1 长上下文很关键**：单层 32768 从 640.4 µs（S=1）→ 112.0 µs（S=16）= **5.7×**

---

## 7. 局限

- **静态 batch（B=1→16）、贪心**；没有 continuous batching / beam。
- **长 prompt 是重复 token 拼的**（语义不重要，测 latency）。
- 只比了 **HF sdpa**（没有比 vLLM 的 paged attention）。
- 单次测量（A1/A2/A3 的 TPOT 取 16–64 步 median）；没有多 seed。
- 没有 CUDA graph；Python 开销仍在。
- KV 是 fp16，跟模型的 fp16 一致；没有量化。

---

## 8. 文件

| 阶段 | 脚本 | job |
|---|---|---:|
| A0 侦察 | `a0_probe.py` / `submit_a0.sh` | 150874 |
| A1 baseline | `a1_baseline.py` / `submit_a1.sh` | 150888 |
| A2 自写 loop + 对拍 | `a2_paged_e2e.py` / `submit_a2.sh` | 150897 |
| A3 上下文 sweep | `a3_context_sweep.py` / `submit_a3.sh` | 150900 |
| A4 端到端并发 | `a4_batched_e2e.py` / `submit_a4.sh` | 153949 |

前置：Triton-PagedAttention-Decode（v1→v3 的 kernel 优化）· [报告九](experiment_report_09_triton_kernels.md)
