---
tags:
  - experiment
  - vllm
  - triton
  - hpc
status: 完成
created: 2026-12-27
---

# 报告十二 · vLLM 0.6.6 的 paged attention vs 我们的 gqa_decode_v3

> 西电超算 · gpu_4090 · RTX 4090 · 2026-12-27
> jobs：**153958 (probe) · 153966 (probe2) · 153977 (probe3) · 153995 (v1 bench) · 154000 (forward_decode bench)**
> 脚本：`b4_vllm_probe*.py/sh`、`b4_vllm_bench.py/sh`、`b4_vllm_bench2.py/sh`

---

## 0. 一句话

同一批 KV、同一 shape、同一个 `triton.testing.do_bench`：

- **vLLM 0.6.6 的 `paged_attention_v1`（直连 kernel）**：比我们慢 **2.3–5×**
- **vLLM 的默认路径 `PagedAttention.forward_decode`**（按它自己的 heuristic 选 **v2 split-K**）：
  比 v1 快 1.26–3.7× → 和我们比，**我们仍快 10–84%**
- 正确性：`max|fd−our| = 0.0001`；rel err 都是 fp16 量级

---

## 1. 环境：vllm env 的 torch 坏了 —— 怎么修的

vllm conda env：`/public/apps/linux-rocky9-x86_64/anaconda3/envs/vllm`（python 3.12.8）

第一次 import 报：

```
ImportError: .../vllm/.../nvidia/cusparse/lib/libcusparse.so.12:
  undefined symbol: __nvJitLinkComplete_12_4, version libnvJitLink.so.12
```

根因：`LD_LIBRARY_PATH` 里有 `/usr/local/cuda-12.2/lib64` → 旧的 `libnvJitLink` 先被加载。

**修法**：把 vllm env 自己的 nvidia pip 库放到 `LD_LIBRARY_PATH` 最前（每个 job 的 shell 里）：

```bash
SP=$VLLM_ENV/lib/python3.12/site-packages
NVLIB=""
for d in "$SP"/nvidia/*/lib; do NVLIB="$NVLIB$d:"; done
export LD_LIBRARY_PATH="$NVLIB$LD_LIBRARY_PATH"
```

→ `torch 2.5.1+cu124` cuda True · **vllm 0.6.6.post1** · triton 3.1.0

---

## 2. vLLM 的 KV cache 布局（要和我们的转换）

vLLM 0.6.6（`vllm/utils.py`）：

```
x = 16 // element_size = 8 （fp16）
key_cache  : (num_blocks, num_kv_heads, head_size // x, block_size, x)  = (nb, 2, 16, 32, 8)
value_cache: (num_blocks, num_kv_heads, head_size, block_size)         = (nb, 2, 128, 32)
```

我们的：`(nb, block_size, Hkv, D)`。转换：

```
kcv = kc.permute(0,2,3,1).reshape(nb,Hkv,D//8,8,bs).permute(0,1,2,4,3).contiguous()
vcv = vc.permute(0,2,3,1).contiguous()
```

op（`vllm._custom_ops.paged_attention_v1`）：

```
paged_attention_v1(out, query, key_cache, value_cache, num_kv_heads, scale,
                   block_tables, seq_lens, block_size, max_seq_len,
                   alibi_slopes, kv_cache_dtype, k_scale, v_scale, ...)
→ 我们用 alibi_slopes=None, kv_cache_dtype="auto", k_scale=v_scale=1.0
```

---

## 3. 为什么不能只比 v1

vLLM 0.6.6 的 `vllm/attention/ops/paged_attn.py` 里：

```
use_v1 = (max_seq_len <= 8192
          and (max_num_partitions == 1 or num_seqs * num_heads > 512))
```

- 我们三个配置 `num_seqs * num_heads` = 96/96/12 → 不 > 512
- `max_num_partitions = ceil(max_seq_len / 512)` = 8/2/8 → ≠1
- **→ vLLM 会选 v2（split-K / partition 版）**

所以补了 `PagedAttention.forward_decode(...)`（签名照它自己的）—— 它内部做 v1/v2 选择 + 分配 scratch。

---

## 4. 结果

| B | L | vLLM v1 | **vLLM forward_decode (→v2)** | ours (S=4) | fd/our | v1/our |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4096 | 165.7 | **69.0** | **62.6** | **1.102** | 2.645 |
| 8 | 1024 | 58.9 | **46.8** | **25.4** | **1.844** | 2.320 |
| 1 | 4096 | 163.4 | **43.9** | **32.6** | **1.346** | 5.011 |

（µs；`fd/our > 1` 表示我们更快）

**GB/s（unique KV）**：B=8 L=4096：fd 486.2 vs ours **535.7**。

**正确性**（vs fp32 ref）：fd rel 4.77–4.95e-4；ours 2.74–2.77e-4；`max|fd−our| = 0.0001`。

**v2 比 v1 快**：B=8 L=4096 → 0.417×（69.0/165.7）；B=1 L=4096 → 0.269×；B=8 L=1024 → 0.795×。

---

## 5. 怎么解读 / caveats

- **对手是 vLLM 0.6.6.post1（2024-12 的版本）**，不是最新 vLLM（0.20 等）。最新版可能换了更好的 attention 后端——不能外推说「比现在的 vLLM 快」。
- **只是 kernel 级**（同一批 KV、同一 shape 的 paged attention op），不是「整个引擎」的对比
  （vLLM 还有调度、continuous batching 等）。
- 我们的配置是 GQA（Hq=12, Hkv=2, G=6）。**我们的 kernel 是 GQA-aware 的（6 个 q head 共用一次 K/V 读）；
  vLLM 0.6.6 的 kernel 不按 group 共享 → 这很可能是优势的主要来源。**
- `do_bench` 同方法同作业；ours 的每次调用包含它自己的 output 分配，vLLM fd 包含 scratch 分配——口径一致。
- vLLM v1 的 rel err 4.4e-4、v2 fd 4.9e-4 略高于我们的 2.7e-4（都在 fp16 量级）。

---

## 6. 一句话总结（可以进简历）

> 在与 vLLM 0.6.6.post1 的 paged attention（默认 v2 路径）同 shape 对比中，
> 我们的 GQA-aware Triton paged decode kernel 仍快 **1.10–1.84×**（B=8 L=4096：62.6 vs 69.0 µs）。

**相关**：[报告九](experiment_report_09_triton_kernels.md)（Triton kernel）· [报告十](experiment_report_10_end_to_end_qwen.md) · [报告十一](experiment_report_11_cuda_paged_decode.md)
