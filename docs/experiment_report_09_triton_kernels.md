---
tags:
  - experiment
  - triton
  - hpc
  - report
status: 完成
created: 2026-12-25
---

# Triton 实验报告：从 Tutorial 到 PagedAttention Decode

> **平台**：西安电子科技大学 高性能计算（专用超算）中心 · 景行调度 · `gpu_4090` 队列
> **GPU**：NVIDIA GeForce RTX 4090（sm_89）· torch 2.5.1 · triton 3.1.0 · Python 3.12.2
> **日期**：2026-12-25 · **11 个作业**（150411 → 150868）
> **代码**：`D:\ds\hpc\`（`tut01_bench.py` … `tut06c_combine_tune.py`）

---

## 0. 速览

| 实验 | 一句话结果 |
|---|---|
| Tutorial 01 · vector add | 带宽到 **914.5 GB/s**，4090 标称的 90.7%；拟合 `t=6.7µs + bytes/920GB/s` |
| Tutorial 02 · fused softmax | 对 fp32 正确；**16.0 vs torch 16.8 µs（1.05×）**，710 GB/s |
| Tutorial 03 · matmul（tiled GEMM）| 4096³ **175.6 TFLOPS**（106% of 165.2 标称 → 标称偏低）；Triton 比 cuBLAS 快 4–24% |
| Tutorial 04 · FlashAttention | 显存 **4.56 → 0.14 GB（32.6×）**；SDPA 的 88% |
| Tutorial 04 调优 | exp2 **+7.5%**（同作业 A/B）；v2 = 119.0 TFLOPS |
| Tutorial 05 · LayerNorm | **903.9 GB/s（89.7% peak）**，比 torch 快 11–17% |
| **PagedAttention decode** | v1 400.9 µs → **v3 62.2 µs（6.45×）**；**539.8 GB/s（53.6% peak）** |

---

## 1. 环境与测量协议

### 1.1 环境

| 项 | 值 |
|---|---|
| 集群 | 西电超算，景行调度（jsub/jjobs/jctrl） |
| 队列 | `gpu_4090`：1 GPU + 8 CPU 核/作业，`-W` 20–30 min |
| GPU | NVIDIA GeForce RTX 4090，24564 MiB，capability **(8,9)** |
| driver / CUDA | 595.104.02 / 13.2（driver 显示）；`torch.version.cuda` 12.4 |
| PyTorch / Triton / Python | 2.5.1 / **3.1.0** / 3.12.2 |
| 加载方式 | `module purge; module load python/pytorch-2.5.1` |

| 参照峰值 | 值 |
|---|---:|
| 4090 显存带宽（标称） | 1008 GB/s |
| 4090 FP16 Tensor 稠密（标称） | 165.2 TFLOPS |
| ridge point | 165.2e12 / 1008e9 ≈ **164 FLOP/byte** |

> 注：实测 175.6 TFLOPS > 165.2 → **标称不是硬上限**（boost 时钟 / 口径）。下面的 `%peak` 只用标称值做同一套参照，不能当绝对结论。

### 1.2 测量协议（踩过的坑）

1. **计时用 `triton.testing.do_bench`**（CUDA events + warmup 25 + rep 100），不用 `time.time()`。
   probe 用 `time.time()` 得 17 µs，同一 n 用 do_bench 得 6.6 µs → `time.time()` 混入 Python 开销。
2. **跨作业不可比**：同一段 SDPA 代码，150844 是 143.3 TFLOPS、150851 是 131.1 TFLOPS（**−8.5%**，不同节点/时间）。
   → 任何「A 比 B 快」的结论都要：**同一作业、同一张卡、交错、多轮取 median**（见 150854 的 A/B 协议）。
3. **小 n 会被 launch overhead 盖住**：n=98432 时 5 个 BLOCK_SIZE 全是 6.5 µs（差 3%），
   放大到 n=64M 才露出约 1% 的差别。**扫参数要在足够大的 n 上扫。**
4. **%peak 的「口径」**：分母不同结论完全不同（unique bytes vs logical bytes，见 §5.1）。
5. shared memory 硬上限 **101,376 B / block**（4090）：超过就是 `OutOfResources`，要靠降 `num_stages` / block。

---

## 2. Tutorial 01 — vector add：带宽与 Roofline

**kernel**：`pid * BLOCK_SIZE + tl.arange` → `mask` → `tl.load` ×2 → `tl.store`。

### 2.1 BLOCK_SIZE sweep（n=98432，小）

| BLOCK | grid | µs | GB/s |
|---:|---:|---:|---:|
| 256 | 385 | 6.49 | 182.1 |
| 512 | 193 | 6.60 | 178.9 |
| 1024 | 97 | 6.60 | 179.1 |
| 2048 | 49 | 6.53 | 181.0 |
| 4096 | 25 | 6.67 | 177.0 |

→ 几乎全平：6.5–6.7 µs 里主要是 **launch 固定开销 ~6.7 µs**（数据 1.18 MB 只要 1.3 µs）。

### 2.2 size sweep（BLOCK=1024）：带宽随 n 爬升

| n | µs | GB/s |
|---:|---:|---:|
| 65,536 | 5.39 | 145.9 |
| 262,144 | 8.09 | 388.8 |
| 1,048,576 | 18.20 | 691.4 |
| 4,194,304 | 65.39 | 769.7 |
| 16,777,216 | 228.79 | 880.0 |
| **67,108,864** | 880.57 | **914.5** |

线性拟合：**`t(µs) ≈ 6.7 + 1086.5 × GB`** → 斜率 ≈ **920 GB/s**；截距 6.7 µs = launch 开销。

### 2.3 n=64M 的 BLOCK_SIZE sweep（大）

| BLOCK | µs | GB/s |
|---:|---:|---:|
| 256 | 878.73 | 916.4 |
| 512 | 878.51 | 916.7 |
| 1024 | 879.66 | 915.5 |
| 2048 | 885.16 | 909.8 |
| 4096 | 887.20 | 907.7 |

→ 大 n 下有差别，但只有 ~1% → **memory-bound 的 vector add，BLOCK_SIZE 不是关键变量**。

### 2.4 Roofline 校验

```
vector add: OI = 1 FLOP / (3×4 B) = 0.0833
roofline 上限 = 1008 GB/s × 0.0833 = 84.0 GFLOP/s
实测 n=64M: 76.2 GFLOP/s → 90.7% of roofline
```
→ **用 P0-4 的 roofline 验证了自己的 kernel**；0.083 远在 ridge 164 的左边 → memory-bound，符合预期。

---

## 3. Tutorial 02 — Fused Softmax

**要点**：一个 program 处理一行；`other=-inf` 处理越界；`row - max` 数值稳定；一次 load → 算完 → 一次 store。

| shape | triton µs | torch µs | ratio | allclose | max\|diff\| |
|---|---:|---:|---:|---|---:|
| (1823, 781) | **16.0** | 16.8 | 1.05× | True | 7.45e-9 |
| (512, 4096) | **23.2** | 23.7 | 1.02× | True | — |

`(1823,781)` 的 effective bandwidth = **710.5 GB/s**。

**为什么只有 1.05×？** 比的是 `torch.softmax`（它自己已是 fused CUDA kernel）；
若对比「5 个 PyTorch op 拼出来」，差距会大得多。→ **1.05× 是「手写 Triton vs 官方实现」，不是「融合 vs 不融合」。**

710 GB/s < vector add 的 916 → softmax 多了行内 max/sum reduction + exp。

---

## 4. Tutorial 03 — Matmul（tiled GEMM）

`tl.dot` + `BLOCK_M/N/K` + `GROUP_SIZE_M`（L2 分组）+ autotune（8 configs，key=M,N,K）。
`accumulator` fp32，最后转 fp16；mask 用 `offs_k < K - k*BLOCK_K`。

### 4.1 正确性（对 fp32 参考）

6 个 shape 全 PASS：rel err 全部 **2.03e-4 – 2.09e-4**（fp16 输入输出的舍入量级）。
含非 2 的幂 `(1000, 1234, 777)` → mask/`%` 的取模处理有效。

### 4.2 性能（M=N=K）

| n | triton µs | triton TF | torch µs | torch TF | T/T | OI | roof TF | %roof |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 6.7 | 5.0 | 7.3 | 4.6 | 1.09 | 85.3 | 86.0 | 5.8% |
| 512 | 11.2 | 23.9 | 11.9 | 22.5 | 1.06 | 170.7 | 165.2 | 14.5% |
| 1024 | 26.6 | 80.9 | 33.0 | 65.0 | **1.24** | 341.3 | 165.2 | 48.9% |
| 2048 | 106.1 | 161.9 | 118.8 | 144.6 | 1.12 | 682.7 | 165.2 | 98.0% |
| 4096 | 782.6 | **175.6** | 812.3 | 169.2 | 1.04 | 1365.3 | 165.2 | **106.3%** |

**autotune 选的 best config 随 n 变**：

| n | BLOCK_M×N×K | warps | stages |
|---:|---|---:|---:|
| 256 / 512 | 64×32×32 | 2 | 5 |
| 1024 | 128×64×32 | 4 | 4 |
| 2048 / 4096 | 128×128×32 | 4 | 4 |

### 4.3 两个反直觉的点

- **106.3% of 标称** → 说明 165.2 不能当硬上限（boost 时钟高 / 口径差）。**「超过峰值」这种话不能写。**
- **小 n 离 roofline 很远**（256 只有 5.8%）：roofline 是**上限不是预测**；
  小 n 被 launch 开销 (~6 µs) + 并行度不足（tile 数 < 128 SM）主导。n ≥ 2048 才进甜区。

### 4.4 GROUP_SIZE_M（L2 分组）实验

| n | G=1 µs | G=8 µs | speedup |
|---:|---:|---:|---:|
| 2048 | 110.6 | 109.8 | 1.007× |
| 4096 | 811.2 | 811.4 | 1.000× |

→ **4090 上看不出效果**：L2 72 MB，2048² fp16=8 MB / 4096²=33.5 MB 基本装得下。
→ tutorial 的 L2 分组优化对这个卡/规模没收益（如实报告）。

---

## 5. Tutorial 04 — FlashAttention（低内存）

**在线 softmax**：`m_i, l_i, acc` 的 running 状态；一个 program 一行；`tl.dot(q, k^T)`、`tl.dot(p, v)`；
causal 走 `hi = min(cdiv(N,BN), cdiv((pid_m+1)*BM,BN))`，逐元素 mask `offs_m>=offs_n`。

### 5.1 正确性（8/8 PASS）

4 个 shape × {causal False, True}：`(1,4,256,64) (2,8,512,64) (1,4,1024,128) (1,4,777,64)`；
rel err 2.45e-4 – 2.97e-4。**因果/非因果、奇数 N 都对。**

### 5.2 性能（B=1 H=32 D=128 causal）

| N | triton µs | triton TF | sdpa µs | sdpa TF | T/S | OI | %roof |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 47.9 | 44.8 | 48.3 | 44.4 | 1.01 | 128 | 34.7% |
| 1024 | 124.0 | 69.3 | 102.7 | 83.6 | 0.83 | 256 | 41.9% |
| 2048 | 351.2 | 97.8 | 287.0 | 119.7 | 0.82 | 512 | 59.2% |
| 4096 | 1168.6 | 117.6 | 958.9 | 143.3 | 0.82 | 1024 | 71.2% |

### 5.3 ★ 显存：O(N²) → O(N) 实测确认

| N | naive (O(N²)) | triton flash | sdpa |
|---:|---:|---:|---:|
| 1024 | 0.34 GB | **0.04** | 0.04 |
| 2048 | 1.20 GB | **0.08** | 0.08 |
| 4096 | **4.56 GB** | **0.14** | 0.14 |

**N=4096：4.56 → 0.14 GB = 32.6×。** 0.14 GB ≈ Q,K,V,Out 四个张量本身（0.134 GB）→ 真的没有 N×N 中间矩阵。
naive ∝ N²（0.34→1.20→4.56），flash ∝ N（0.04→0.08→0.14）。

### 5.4 分块扫描 → 爆 shared memory

| BM | BN | warps | µs | TFLOPS |
|---:|---:|---:|---:|---:|
| 64 | 64 | 4 | 423.1 | 81.2 |
| 128 | 64 | 8 | 351.0 | **97.9** |
| 128 | 128 | 8 | ❌ OOR：163,842 > 101,376 |
| 64 | 128 | 4 | ❌ OOR：163,840 > 101,376 |

### 5.5 调优（150851 / 150854）

**exp2 技巧**：`qk_scale = sm_scale * log2(e)`，`tl.math.exp2` 代替 `tl.exp`；数学等价。
**同作业 A/B（150854，5 轮交错，取 median）**：

| N | v1 exp µs | v2 exp2 µs | 1→2 | SDPA µs | v2/SDPA |
|---:|---:|---:|---:|---:|---:|
| 4096 | 1243.2 | **1155.3** | **1.076×** | 1018.6 | 0.882 |
| 2048 | 374.2 | **349.1** | **1.072×** | 302.3 | 0.866 |

→ **exp2 快约 7.5%，两个尺寸一致、五轮分布很紧（±0.03%）→ 不是噪声。**
→ 之前「82% → 94%」的说法是跨作业噪声；**正确结论：v2 = SDPA 的 88.2% / 86.6%**。
→ `max|v1−v2| = 0.000488`，数值一致。
→ 150851 的 num_stages sweep（N=4096）：最好 128×64×8×stage3 = 1114.9 µs / 123.3 TF；stage4 OOR（131,074）；
   BLOCK_N=128 在 stage1/2 能跑（117.0/119.5 TF）但不如 123.3。

---

## 6. Tutorial 05 — LayerNorm

一个 program 一行：`mean=tl.sum(x)/N`，`var=tl.sum(xbar²)/N`，`rstd=1/sqrt(var+eps)`，
`y=(x−mean)·rstd·w + b`；x 转 fp32 算，store 转回 fp16；`other=1.0` 的 w 补位；masked `tl.where`。

### 6.1 正确性：10/10 PASS

5 个 (M,N) × 有无 bias（含 **N=768 非 2 的幂**）；rel err **4.0e-6 – 5.8e-6**。
（← 比 matmul 的 2e-4 小很多，因为 LayerNorm 输出被归一化到 O(1)、误差是 fp16 输出舍入）

### 6.2 性能（M=4096，memory-bound）

| N | triton µs | torch µs | triton GB/s | torch GB/s | T/torch | %peak |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 14.3 | 14.0 | 585.5 | 598.0 | 0.98 | 58.1% |
| 1024 | 22.4 | 24.9 | 749.8 | 674.9 | **1.11** | 74.4% |
| 2048 | 40.4 | 47.3 | 829.8 | 710.0 | **1.17** | 82.3% |
| 4096 | 76.9 | 87.0 | 872.7 | 771.3 | **1.13** | 86.6% |
| 8192 | 148.5 | 170.8 | **903.9** | 786.2 | **1.15** | **89.7%** |

**N≥1024 时 Triton 比 torch 快 11–17%；N=8192 到 903.9 GB/s = 89.7% peak。**

### 6.3 num_warps sweep：几乎不影响

| | warps 4 | 8 | 16 |
|---|---:|---:|---:|
| N=4096 | 857.3 | 857.8 | 873.3 GB/s |
| N=8192 | 884.2 | 888.7 | 881.2 GB/s |

差距 < 2% → 噪声水平。

---

## 7. Capstone —— PagedAttention decode kernel

### 7.1 问题与设定

**模型配置**（Qwen2.5-1.5B 风格 GQA）：
`num_heads (Hq) = 12`, `num_kv_heads (Hkv) = 2`, `GROUP = Hq/Hkv = 6`, `head_dim D = 128`, fp16。

**paged KV 布局**：

```
q          : (B, 12, 128)
k_cache    : (num_blocks, block_size, 2, 128)
v_cache    : (num_blocks, block_size, 2, 128)
block_table: (B, max_blocks) int32    逻辑块 → 物理块
seq_lens   : (B,) int32
```

**Roofline（decode）**：

```
FLOPs (per step) = 4·B·Hq·L·D         （QK: 2·B·Hq·L·D；PV 再来一份）
unique KV bytes  = 4·B·Hkv·L·D        （K、V 各 fp16=2B）
→ OI = Hq/Hkv = GROUP = 6 FLOP/byte
```

**ridge 164 → OI=6 远在左边 → 极端 memory-bound。6.05 TFLOP/s 是它的 roofline 上限。**

### 7.2 v1 — 每个 (b, h) 一个 program（400.9 µs 的起点）

grid = (B, Hq)，`kv_h = h // GROUP`，逐逻辑块 `block_table[b,i]` 查表 → load k,v → 在线 softmax。
QK 用 `tl.sum(q[None,:]*k, axis=1)`（M=1，不走 tensor core）。

**正确性 5/5 PASS**（rel 2.03e-4 – 2.11e-4）：非对齐 [1024,500] / [777]、小 seq [64,33]、bs=32、MHA。

| 实验 | 结果 |
|---|---|
| **E1 seq_len**（B=8,bs=16）| 1024: 112.3 / 4096: 391.2 / 8192: 765.7 µs；**paged 比 dense 慢 2–8%**（0.979/0.924/0.947）→ paging 间接代价 |
| **E2 batch**（L=4096,bs=16）| B=1: 366.1 · B=8: 381.9 · B=32: 543.3 µs → **B=1→8 时间几乎没变** → 并行度不足（B=1 只 12 个 program）|
| **E3 block_size** | 16: 381.5 · 32: 282.6 · **64: 226.4 µs** → **1.69×** |
| **E4 GQA** | Hkv=2: 381.5 µs；Hkv=12 (MHA): 439.3 µs → 字节差 6× 时间只差 **1.15×** → **GQA 红利没吃到** |
| **E5 block 顺序** | 顺序 379.6 vs 随机置换 381.5 µs → 无影响 |

**核心诊断（口径）**：v1 的一个 q head 一个 program → 6 个 q head **各自读同一份 KV**。

```
unique bytes  = 4·8·2·4096·128   = 33.5 MB  → 85.8 GB/s  （8.5% peak）
logical bytes = 4·8·12·4096·128  = 201.3 MB → 515 GB/s   （51% peak）
```

→ 「8.5% of peak」是**误导**：实际读的是 6×。带宽并没有那么差，**但带着 6× 冗余**。

**三个 gap**：① GQA 6× 重复读 ② grid = B·Hq 并行度不足 ③ block_size 选小了。

### 7.3 v2 — GQA-aware + split-K

**GQA-aware**：`grid=(B, Hkv, S)`，一个 program 处理一个 kv head 的 **G=6 个 q head**。
Q tile 补零到 `GP=16`（6 有效行）→ `tl.dot(q, k^T)` [16,128]×[128,BN] → [16,BN]；`tl.dot(p,v)` → [16,128]。
**K/V 只 load 一次**。

**split-K**：把 seq 的 blocks 均分给 S 个 program；partial `(m_s, l_s, acc_s)`（fp32）→ combine：

```
m = max_s m_s ;  w_s = exp(m_s − m) ;  out = Σ_s w_s·acc_s / Σ_s w_s·l_s
```

正确性 **7/7 PASS**（rel 2.47e-4 – 2.76e-4）：S=1/4/16、非对齐、bs=32、MHA。

**B1 v1 vs v2（B=8 L=4096 bs=16，同一作业）**

| method | µs | unique GB/s | speedup |
|---|---:|---:|---:|
| v1 | 400.9 | 83.7 | 1.00 |
| **v2 S=1** | 164.0 | 204.6 | **2.44×** |
| v2 S=2 | 113.0 | 296.9 | 3.55× |
| v2 S=4 | 91.4 | 367.2 | 4.39× |
| **v2 S=8** | **87.4** | **384.1** | **4.59×** |
| v2 S=16 | 90.5 | 370.6 | 4.43× |
| v2 S=32 | 96.3 | 348.3 | 4.16× |

→ **GQA-aware 单独（S=1）就 2.44×**；再加 split-K 到 S=8 是 4.59×。

**B2 block_size × S（µs）**

| bs | S=1 | S=4 | S=8 | S=16 |
|---:|---:|---:|---:|---:|
| 16 | 158.6 | 91.2 | 87.8 | 90.0 |
| 32 | 89.1 | 85.2 | 86.8 | 89.3 |
| **64** | **69.2** | 86.2 | 86.9 | 90.1 |

→ 全局最优 **bs=64, S=1 → 69.2 µs → 485.0 GB/s（48.1% peak）→ 相对 v1 5.79×**。
→ **但 bs=64 时 S>1 反而变慢** → torch combine 的几十 µs 吃掉了 split-K 的收益。

**B3 B=1（并行度饥饿）**：364.8 → v2 S=32 **47.4 µs（7.70×）**（S=8:52.3 / S=64:54.5 / S=1:156.5）。
**B4 GQA 红利**：v2 下 Hkv=2 → 87.3 µs、Hkv=12 → 320.8 µs → **GQA 比 MHA 快 3.67×**（v1 只有 1.15×）✅。

### 7.4 v3 — Triton combine kernel + 调优

**`_combine_splits`**：`grid=(B*Hq,)`，一个 program 一行 D=128：
`m=max_s PM[s]` → `w=exp(PM[s]−m)` → `l+=w·PL[s]`, `acc+=w·PAcc[s]` → `out=acc/l` → store fp16。
**把 combine 从「几条 torch 小 kernel + Python 开销」变成 1 次 Triton launch。**

**v2（torch combine）vs v3（Triton combine）**：

| bs | S | v2 µs | v3 µs | speedup |
|---:|---:|---:|---:|---:|
| 16 | 4 | 91.6 | 67.9 | 1.35× |
| 16 | 8 | 85.6 | 62.4 | 1.37× |
| 16 | 16 | 88.3 | 63.6 | 1.39× |
| 64 | 4 | 84.4 | 62.7 | 1.35× |
| 64 | 8 | 85.7 | 62.8 | 1.36× |

→ 省 ~24–26 µs → **1.35–1.39×**；split-K 在 bs=64 下也有收益了（84.4 → 62.7）。
正确性 5/5 PASS（rel 2.46–2.69e-4）。

**调优 num_warps × num_stages（B=8 L=4096）**

| bs | S | 最优 warps | stages | µs | unique GB/s |
|---:|---:|---:|---:|---:|---:|
| 64 | 1 | 4 | 3 | 69.1 | 485.7 |
| **32** | **4** | **4** | **3** | **62.2** | **539.8** |
| 16 | 8 | 4 | 4 | 62.3 | 538.3 |

- bs=64 S=1 stage3 = 69.1（与上轮 69.2 一致，**可复现**）；stage2=94.9；stage4 OOR (104,448>101,376)
- warps 4 vs 8：差 <1%
- bs=128 → OOR（139,264 > 101,376）
- **BEST：`bs=32, S=4, warps=4, stages=3` → 62.16 µs → 539.8 GB/s = 53.6% peak**

### 7.5 总账

| 版本 | 配置 | µs | unique GB/s | vs v1 |
|---|---|---:|---:|---:|
| v1 | per-q-head，bs16 | 400.9 | 83.7 | 1.00 |
| v2 | bs64, S1 | 69.2 | 485.0 | 5.79× |
| **v3** | bs32, S4, w4, st3 | **62.2** | **539.8** | **6.45×** |

**三个不同 config 都落在 ~62 µs 的平台 → 配置层面的收益到头了。**
剩余空间在结构：**`GP=16` 对 `GROUP=6` 有 62.5% 的行是补零空转**。

---

## 8. 结论与反思

1. **Roofline 是上限，不是预测**。小 n 时离它很远（matmul n=256：5.8%）；要到 n≥2048 才进甜区。
   vector add 的 90.7%、LayerNorm 的 89.7% 是「大尺寸 + memory-bound」才达到的。
2. **测量方法学是结论的一部分**：`do_bench` 而不是 `time.time()`；**同作业交错 A/B** 而不是跨作业比；
   多轮 median 而不是单次。跨作业 8.5% 的波动足以反转结论（「94%」那次）。
3. **「百分比」要写清口径**：unique 字节 vs logical 字节（v1 的 8.5% vs 51%），
   标称峰值 vs 实测上限（106.3%），这些差 6 倍/百分之几 — 不写清楚就是误导。
4. **GQA 的收益来自「共享」**：naive 的 per-q-head kernel 白白多读 6 遍 KV；
   GQA-aware 后 GQA 才比 MHA 快 3.67×。
5. **配置到顶后，瓶颈在结构**：v3 的三个不同 config 都在 62 µs 平台；
   GP=16 的 padding 空转（62.5%）是明显的下一步。
6. **shared memory 是硬墙**：101,376 B/block → 反复出现 `OutOfResources`；`num_stages` 是它的旋钮。

## 9. 局限

- 单一 GPU（RTX 4090, sm_89），单一软件栈（torch 2.5.1 / triton 3.1.0）；没有跨硬件。
- 合成数据（randn）；未在真实模型权重 / 真实 serving 循环里验证。
- decode 只测**单 query**（M=1）的 paged attention；没有 prefill / chunked prefill / 连续批处理。
- 没有硬件计数器（ncu）→ 瓶颈归因是推理，不是实测（没有 measured occupancy / L2 hit rate）。
- 没有与生产 kernel（vLLM 的 paged_attention、FlashInfer）对比；我们的 dense 基线是自己写的。
- 用了自定义的 paged 布局；和 vLLM 的具体布局（如 K/V 交错）可能不同。
- `%peak` 用 165.2/1008 的标称；已经知道 ± 数 % 的偏差。
- v2 的 combine 有 Python 开销（已由 v3 修）；v3 的 combine 的 `num_warps` 固定为 4，未调。

## 10. 可继续的方向

- **GP 补齐浪费**：G=6 补到 16 → 62.5% 行空转。可尝试把 2 个 kv head 合到一个 program（12 行），
  或换 vector 版（不用 tl.dot）。
- **更多优化**：`tl.range(..., num_stages=...)` 的精细控制、`warp_specialize`（Hopper+）、TMA（Hopper+）、persistent kernel。
- **与生产实现对比**：vLLM 的 paged_attention_v2 / FlashInfer / FlashAttention-SDPA 的真实 kernel。
- **profiling**：ncu 的 occupancy / L2 hit / DRAM throughput。
- **扩大范围**：FP8 KV、GQA 的 group 大小扫描、chunked prefill、实际 vLLM 集成。

## 11. 作业清单（150411 → 150868）

| Job | 脚本 | 内容 | 节点 |
|---:|---|---|---|
| 150411 | `probe_env.py` | 环境探测 + 第一个 Triton vector add（PROBE OK）| gpu09 |
| 150431 | `tut01_bench.py` | Tutorial 01：block/size sweep | gpu09 |
| 150439 | `tut01b_02.py` | 01b（n=64M） + Tutorial 02 fused softmax | gpu09 |
| 150831 | `tut03_matmul.py` | Tutorial 03：tiled GEMM + autotune | gpu08 |
| 150844 | `tut04_flash_attn.py` | Tutorial 04：FlashAttention（正确性/性能/显存）| gpu08 |
| 150851 | `tut04b_tune.py` | 04 调优：exp2 + num_stages | gpu05 |
| 150854 | `tut04c_ab.py` | 04 同作业 A/B：exp vs exp2 | gpu10 |
| 150855 | `tut05_layernorm.py` | Tutorial 05：LayerNorm | gpu05 |
| 150861 | `tut06_paged_decode.py` | PagedAttention decode v1（+ 5 组实验）| gpu04 |
| 150865 | `tut06b_gqa_splitk.py` | v2：GQA-aware + split-K | gpu04 |
| 150868 | `tut06c_combine_tune.py` | v3：Triton combine + 调优 | gpu05 |

子报告：Triton-Tutorial01-带宽实验 · Triton-Tutorial02-FusedSoftmax · Triton-Tutorial03-Matmul · Triton-Tutorial04-FlashAttention · Triton-Tutorial05-LayerNorm · Triton-PagedAttention-Decode

相关概念：Roofline模型·图解通俗版 · PagedAttention · GPU内存空间与同步 · GPU Tile编程模型·图解通俗版
