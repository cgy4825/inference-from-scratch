---
tags:
  - experiment
  - cuda
  - triton
  - hpc
  - report
status: 完成
created: 2026-12-25
---

# 报告十一 · CUDA C++ 重写 PagedAttention decode：Triton vs CUDA

> 西电超算 · gpu_4090 · RTX 4090（所有 job 都在 **gpu09**）· 2026-12-25
> jobs：**150921 (B0 工具链) · 150924/150925 (B1 CUDA v1) · 150927/150928 (B2 首次) · 150930/150932 (B2 修复后) · 150937 (G=7 验证)**
> 代码：`D:\ds\hpc\paged_decode_cuda.cu` · `paged_decode_cuda_v2.cu` · `b1_cuda_bench.py` · `b2_cuda_v2_bench.py`

---

## 0. 一句话

用 **CUDA C++** 把 Triton v3 的 GQA-aware + split-K paged decode 重写了一遍：

- **v1**（朴素 CUDA：无流水线）→ 正确性 5/5 PASS，但 S=4 时 **130.7 µs vs Triton 62.4（2.09× 慢）**
- **v2**（`cp.async` 双缓冲 + exp2 + float2 q 读）→ **62.0 µs @ S=8 vs Triton 62.1–62.4 µs → 持平，略快 ~1%**
- 期间抓到一个 **尺度 bug**（`expf` vs `exp2f` in combine）→ 修完正确性 PASS
- **Triton 自动做的事（`num_stages=3`），CUDA 里要自己写 cp.async 双缓冲** —— 这是这一篇最大的对照点

---

## 1. B0 工具链（150921）

| 项 | 值 |
|---|---|
| nvcc | `module load cuda/12.4.0` → **Cuda 12.4.99**（`/public/apps/linux-rocky9-x86_64/nvidia/cuda/12.4.0/bin/nvcc`）|
| g++ | 11.3.1 |
| 编译测试 | `nvcc -O2 -arch=sm_89` hello.cu → 运行输出「hello from cuda: 42」，exit 0 |
| 其它 | `/usr/local/cuda-12.2` 也在；python 与 cuda module 别在同 job 混着 load（分开 build/benchmark job）|

**构建**（`b1_build.sh` / `b2_build.sh`）：

```
module purge; module load cuda/12.4.0
nvcc -O3 -std=c++17 -arch=sm_89 -Xcompiler -fPIC -shared \
     -Xlinker -rpath=<cuda/lib64> paged_decode_cuda[_v2].cu -o libpaged_cuda[_v2].so
```
→ 第一次就 **nvcc exit 0**（1.03 MB / 1.03 MB 的 .so）；Python 用 `ctypes.CDLL` + `data_ptr()` 调 extern "C" launcher。

---

## 2. CUDA v1 —— 对齐 Triton v3 的算法（150925）

### 2.1 设计

```
grid  = (S, Hkv, B)              block = G*32 (=6*32=192 线程, G=6)
每个 warp 管一个 q head:  g → hq_idx = hkv*G + g

shared (~19.7 KB):
  sk[32][130] half   ← K block (BN=32 × D=128)，ST=130 padding（防 bank conflict）
  sv[32][130] half
  sq[G][128] float

一轮:
 ① 192 线程合作 load K/V 32×128 → shared（half2）
 ② __syncthreads()
 ③ QK：lane ℓ 负责 token ℓ → Σ_d q[d]·k[ℓ][d]（half2 读，D=128 次 FMA）→ *sm_scale
 ④ 在线 softmax：__shfl_xor_sync 做 max/sum（m_i, l_i, alpha 的递推）
 ⑤ PV：lane ℓ 负责维度 ℓ*4..ℓ*4+3；for n in 0..31: pn=__shfl_sync(p,n); acc += pn·v[n][ℓ*4..+3]
 ⑥ __syncthreads() → 下一块

结束：S==1 → 直接写 out(fp16) ； S>1 → 写 partial → combine kernel（grid B*Hq）
```

**为什么 ST=130**：D=128 → shared 行宽 256B → 32 lane 同 bank → 32 路 conflict；+2 后行宽 130 halfs → conflict-free。

### 2.2 正确性 5/5 PASS

| B | lens | Hq | Hkv | bs | S | rel |
|---:|---|---:|---:|---:|---:|---:|
| 2 | [1024, 500] | 12 | 2 | 32 | 1 | 2.110e-04 |
| 2 | [1024, 500] | 12 | 2 | 32 | 4 | 2.110e-04 |
| 1 | [777] | 12 | 2 | 32 | 8 | 2.026e-04 |
| 2 | [64, 33] | 12 | 2 | 32 | 1 | 2.060e-04 |
| 2 | [512, 512] | 12 | **12**（MHA）| 32 | 4 | 1.981e-04 |

### 2.3 性能：**S=4 时 130.7 µs vs Triton 62.4 → 2.09× 慢**

（B=8 L=4096 Hq=12 Hkv=2 D=128 block_size=32）

| S | CUDA v1 µs | Triton µs | CUDA/Triton |
|---:|---:|---:|---:|
| 1 | 470.8 | 92.8 | 5.074 |
| 2 | 242.1 | 68.8 | 3.517 |
| 4 | 130.7 | 62.4 | 2.094 |
| 8 | 83.8 | 62.9 | 1.333 |
| 16 | 69.1 | 63.5 | 1.089 |

**交错 A/B（S=4，3 轮）：130.8 / 130.8 / 130.8 µs 对 62.4 / 62.5 / 62.4 → 2.096×**（三轮几乎完全相同，很稳）

### 2.4 诊断：**latency-bound，缺流水线**

- CUDA 的 S 从 1→16 一直狂涨（470.8→69.1，6.8×）；**Triton 在 S=4 就饱和了**（62.4）。
- v1 每轮是「**同步 load → syncthreads → 算 → syncthreads**」→ 全局访存延迟完全裸露；
  只能靠更多 block（S=16 → 256 blocks）堆并行度才勉强填住 SM。
- **Triton 的 `num_stages=3` 就是软件流水线（async copy）** —— 用更少 block 就藏住了延迟。
  **→ 这正是 v2 要补的。**

---

## 3. CUDA v2 —— `cp.async` 双缓冲 + exp2（150928 / 150932）

### 3.1 改动

| 改动 | 内容 |
|---|---|
| **① cp.async 双缓冲** | 预取下一块 K/V 到另一个 buffer；`cp.async.ca.shared.global … 4`（4B=half2）；`cp.async.commit_group` / `cp.async.wait_group 1`。shared 19.7 KB → **36.4 KB**（2× buffer）|
| **② exp2** | `qk_scale = sm_scale * log2(e)`；`exp2f` 替换 `expf` |
| **③ q float2** | q 从 shared 用 `float2`（ld.shared.v2）读，load 指令减半 |

**流水线时序**（关键）：

```
序：issue(block start) → commit
for ib in [start,end):
    if ib+1<end:  issue(block ib+1 → 另一个 buffer); commit;  wait_group 1
    else:         wait_group 0
    __syncthreads()
    用当前 buffer 算
    __syncthreads()
    cur ^= 1
```

### 3.2 抓到的一个 bug：**combine 里的 `expf` 应该是 `exp2f`**

- v2 的 qk 乘了 log2e → **m_i 是 log2 尺度**（Triton 的 exp2 版也一样）。
- combine 是照抄 v1 的 `expf(pm−m)` → 权重全错 → **所有 S>1 FAIL**（S=1 不经过 combine，所以 PASS）。
- 修复：`exp2f(pm[pc] − m)`。→ 5/5 PASS（rel 2.056e-4 – 2.088e-4，与 v1 几乎一样）。

**教训**：切换 exp→exp2 时，**所有**用到「m/l」的地方都要检查尺度 —— 不只是主 kernel。

### 3.3 修复后的性能（150932，同作业）

（B=8 L=4096 Hq=12 Hkv=2 D=128 bs=32）

| S | CUDA v1 | **CUDA v2** | Triton | v2/v1 | v2/Triton |
|---:|---:|---:|---:|---:|---:|
| 1 | 472.4 | 275.3 | 87.9 | 1.72× | 3.132 |
| 2 | 235.7 | 132.9 | 68.3 | 1.77× | 1.946 |
| 4 | 131.3 | 73.1 | 62.1 | 1.80× | 1.178 |
| **8** | 84.0 | **62.0** | 62.3 | 1.35× | **0.995** |
| 16 | 69.1 | 63.0 | 63.4 | 1.10× | 0.994 |
| 32 | 67.3 | 68.1 | 65.9 | 0.99× | 1.034 |

**交错 A/B（3 轮）**
```
S=8 : CUDA 62.0 / 61.9 / 61.9  vs  Triton 62.4 / 62.8 / 62.4  → 0.994 / 0.986 / 0.991
S=16: CUDA 63.0 / 63.0 / 62.9  vs  Triton 63.8 / 63.4 / 63.7  → 0.987 / 0.994 / 0.987
```

**→ CUDA v2 在 S=8 达到 62.0 µs（unique 541 GB/s，53.7% peak），与 Triton 同一档、略快 0.6–1.4%。**
**→ cp.async 把 S=4 从 131.3 → 73.1（1.80×）；S=8 从 84.0 → 62.0（1.35×）**

---

## 4. Triton vs CUDA —— 对照

| | Triton（v3, `tut06c_combine_tune.py`）| CUDA C++（v2）|
|---|---|---|
| 代码量（整个文件）| 194 行 | 245 行 |
| 调度单位 | program（`tl.program_id`）+ 编译器映射到 block | **block / warp / lane** 全手写 |
| 访存 | `tl.load(ptr, mask=)`、`tl.arange` | 指针 + 手算 `threadIdx.x/32`、`__shfl`，half2 向量化 |
| 共享内存 | 编译器管（爆了报 `OutOfResources: 101376`）| **手动**：`__shared__` + ST=130 padding + 双 buffer |
| 同步 | 编译器插 | 手写 `__syncthreads()` |
| 流水线 | **`num_stages=3` 一个参数** | **手写 cp.async + 双 buffer**（~40 行）|
| 矩阵乘 | `tl.dot` → Tensor Core（Q tile pad 到 16）| **纯 FMA**（没用 mma）|
| 调参 | `num_warps`, `num_stages` | blockDim=G×32、S、padding、cp.async 粒度 |
| 正确性 | PASS | PASS（修完 exp2f）|
| **最佳性能（同作业）** | **62.1 µs @ S=4** | **62.0 µs @ S=8** |
| 达到最优需要的 S | **S=4 就饱和** | 要 **S=8**（更多 block 才喂饱）|
| 开发过程 | 大量调参（num_warps/num_stages/block_size）| 一次编译过；一个尺度 bug；一处 cp.async 改造 |

### 读这张表的三点

1. **性能持平**（62.0 vs 62.1）—— 虽然 CUDA 用的是 FMA 不是 Tensor Core。
   **→ 因为 decode 是 memory-bound（OI=G=6），算力路径根本不重要** —— 这也解释了为什么没有 mma 也能打平。
2. **Triton 用更少的 block 就饱和（S=4 vs S=8）**：它的 `num_stages=3` 流水线是编译器做的，效率好。
   CUDA v1 没流水线时要 S=16 才勉强追上 → **v2 把 cp.async 补上后才在 S=8 打平**。
3. **控制力 vs 抽象**：Triton 少写很多、还能用 `tl.dot`；CUDA 可以精确控制
   shared 布局 / cp.async / 线程映射 —— 但全要自己来。

---

## 3.4 G=7 验证（Qwen2.5-7B 的形状；job 150937，gpu04）

此前只测了 G=6 / G=1。**Qwen2.5-7B 是 Hq=28, Hkv=4 → G=7**（blockDim = G×32 = 224）。

**正确性 4/4 PASS**（rel 2.058e-4 – 2.068e-4）：lens [1024,500] S=1/4、[777] S=8、[64,33] S=1。

**性能（B=8 L=4096 Hq=28 Hkv=4 D=128 bs=32）**

| S | CUDA µs | CUDA GB/s | Triton µs | Triton GB/s | CUDA/Triton |
|---:|---:|---:|---:|---:|---:|
| 4 | 111.7 | **600.7** | 112.4 | 597.3 | 0.994 |
| 8 | 113.0 | 593.6 | 112.9 | 594.5 | 1.001 |
| 16 | 116.5 | 576.2 | 114.7 | 585.3 | 1.016 |

**交错 A/B（3 轮，S=8）**：CUDA 112.3 / 112.3 / 112.2 µs vs Triton 112.9 / 113.1 / 112.8 → **0.992 – 0.995×**。

**→ G=7 上也是持平（CUDA 略快 0.5–0.8%）；600.7 GB/s unique = 59.6% peak；blockDim 224 也正常。**
**→ 「CUDA kernel 只在 G=6 上 work」的质疑 → 不会了。**

---

## 5. 局限

- 只测 **block_size=32**（CUDA kernel `template<D=128, BN=32>`，`block_size != 32` 返回 −1）
- GQA G=6 / G=7 / MHA G=1 都验过；没测 G=2/4 等中间值
- **没用 Tensor Core** 的 CUDA（FMA 版）—— 因为 memory-bound 所以够；真要 compute-bound 得用 mma
- cp.async 用 **4 字节**粒度（shared padding=130 只 4B 对齐）→ 16B + swizzle 还没做
- 没有 ncu profiling（occupancy / L2 命中 / stall 原因都是推断）
- 没有同 Triton 之外的对照（如 vLLM 的 CUDA paged attention）

## 6. 可继续的方向

1. **CUDA + mma**（wmma / mma.sync）：验证「memory-bound 下 Tensor Core 无用」这个说法
2. **16B cp.async + swizzle**（ST=136 或 XOR swizzle）→ 更少指令
3. **BN=64** 的 CUDA 模板（每 lane 2 token）
4. ~~G=7（Qwen2.5-7B）配置下的 CUDA correctness + perf~~ ✅ 已完成（§3.4，job 150937）
5. **端到端**：把 CUDA v2 换进 a2 的 decode loop，对比 Triton 版的 TPOT
6. ncu：看真正的 stall reason（long scoreboard? MIO?）

---

## 7. 作业清单

| Job | 内容 | 输出 |
|---:|---|---|
| 150921 | B0 工具链侦察 | b0.150921.out |
| 150924 | B1 CUDA v1 编译 | b1build.150924.out（nvcc exit 0）|
| 150925 | B1 CUDA v1 正确性 + 性能 | b1.150925.out |
| 150927 | B2 首次编译 | b2build.150927.out |
| 150928 | B2 首次 bench → **S>1 FAIL**（expf 尺度 bug）| b2.150928.out |
| 150930 | B2 修复后重编译 | b2build.150930.out |
| 150932 | B2 修复后 bench → **5/5 PASS** | b2.150932.out |
| 150937 | **G=7 验证**（Hq=28 Hkv=4）→ 4/4 PASS；CUDA/Triton 0.99× | b3.150937.out |

**相关**：Triton-PagedAttention-Decode（Triton v1→v3）· [报告十](experiment_report_10_end_to_end_qwen.md) · [报告九](experiment_report_09_triton_kernels.md) · Triton实验读本-03-PagedAttention-decode
