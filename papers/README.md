# 论文库索引

> AI Infra 推理方向核心论文。按阶段和优先级整理。
> 下载日期：2026-11-30

## 使用方法

**按优先级读**：★★★ 必读 → ★★ 重要 → ★ 用时再查。

**不要一次读太多。** 每读一篇，先回答文档里列的问题，再继续。

## 论文清单

| 文件 | 标题 | 阶段 | 优先级 | 大小 |
|---|---|---|---|---|
| `01_vllm_pagedattention.pdf` | Efficient Memory Management for Large Language Model Serving with PagedAttention | B6c / D | ★★★ | 1.4 MB |
| `02_pope_scaling_inference.pdf` | Efficiently Scaling Transformer Inference (Pope et al., 2022) | C | ★★★ | 1.0 MB |
| `03_orca_osdi22.pdf` | Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI'22) | D | ★★★ | 3.7 MB |
| `04_sarathi_serve.pdf` | Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve | D | ★★ | 1.9 MB |
| `05_mqa_shazeer2019.pdf` | Fast Transformer Decoding: One Write-Head is All You Need (MQA) | B | ★★ | 0.1 MB |
| `06_gqa_ainslie2023.pdf` | GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints | B | ★★ | 0.3 MB |
| `07_speculative_decoding.pdf` | Fast Inference from Transformers via Speculative Decoding | D | ★ | 0.5 MB |
| `08_llama2.pdf` | Llama 2: Open Foundation and Fine-Tuned Chat Models | 参考 | ★ | 13.0 MB |
| `09_deepseek_v2_mla.pdf` | DeepSeek-V2: A Strong, Economical, and Efficient MoE Language Model | 参考 | ★ | 1.5 MB |
| `10_flash_attention.pdf` | FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness | E | ★ | 2.5 MB |
| `11_flash_attention_2.pdf` | FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning | E | ★ | 1.6 MB |
| `12_attention_is_all_you_need.pdf` | Attention Is All You Need (2017) | 已读 | ★ | 2.1 MB |

## 每篇为什么读

### `01_vllm_pagedattention.pdf`
**Efficient Memory Management for Large Language Model Serving with PagedAttention**

- 阶段：B6c / D　优先级：★★★
- KV Cache 显存管理的工业标准。§2 讲清 KV Cache，§4 讲分页管理。当前阶段必读。

### `02_pope_scaling_inference.pdf`
**Efficiently Scaling Transformer Inference (Pope et al., 2022)**

- 阶段：C　优先级：★★★
- 「decode 是 memory-bound」的原始分析出处。算术强度分析就来自这里。

### `03_orca_osdi22.pdf`
**Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI'22)**

- 阶段：D　优先级：★★★
- Continuous Batching（连续批处理）的原始论文。理解 vLLM 调度器必读。

### `04_sarathi_serve.pdf`
**Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve**

- 阶段：D　优先级：★★
- Chunked Prefill：解决长 prompt 阻塞 decode 导致的 TPOT 抖动。

### `05_mqa_shazeer2019.pdf`
**Fast Transformer Decoding: One Write-Head is All You Need (MQA)**

- 阶段：B　优先级：★★
- MQA 原始论文。也是 decode memory-bound 分析的早期来源。全文仅 6 页。

### `06_gqa_ainslie2023.pdf`
**GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints**

- 阶段：B　优先级：★★
- GQA 原始论文。核心是 §2 的定义和 uptraining（如何从 MHA 改造）。

### `07_speculative_decoding.pdf`
**Fast Inference from Transformers via Speculative Decoding**

- 阶段：D　优先级：★
- 投机解码：用一次权重读取生成多个 token，提高算术强度。

### `08_llama2.pdf`
**Llama 2: Open Foundation and Fine-Tuned Chat Models**

- 阶段：参考　优先级：★
- §2 Architecture：看 7B 用 MHA、70B 用 GQA 的工业取舍。

### `09_deepseek_v2_mla.pdf`
**DeepSeek-V2: A Strong, Economical, and Efficient MoE Language Model**

- 阶段：参考　优先级：★
- MLA（Multi-head Latent Attention）：比 GQA 更激进的 KV 压缩。以后再看。

### `10_flash_attention.pdf`
**FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness**

- 阶段：E　优先级：★
- IO-aware 优化的经典。核心思想是减少 HBM 读写，不是减少计算。

### `11_flash_attention_2.pdf`
**FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning**

- 阶段：E　优先级：★
- FlashAttention 的改进版。

### `12_attention_is_all_you_need.pdf`
**Attention Is All You Need (2017)**

- 阶段：已读　优先级：★
- Transformer 原始论文。§3.2 多头注意力、§3.3 位置编码、§3.5 FFN。

## 推荐阅读顺序

### 现在（B 阶段收尾）

1. `01_vllm_pagedattention.pdf` §2 + §4

### C 阶段

2. `02_pope_scaling_inference.pdf` §2–§3（memory-bound 分析）
3. `03_orca_osdi22.pdf`（continuous batching）

### D 阶段

4. `01_vllm_pagedattention.pdf` 全文重读
5. `04_sarathi_serve.pdf`
6. `07_speculative_decoding.pdf`

### E 阶段

7. `10_flash_attention.pdf`
8. `11_flash_attention_2.pdf`

## ⚠️ 不需要读的

- **GPT-3 论文**（`2005.14165`）：75 页，几乎不涉及推理系统，只有架构数字有用
- **GPT-2 论文**：架构细节已在你实现的 nanoGPT 里

**判别标准：你要读的是「怎么让推理更快更省」，不是「模型有多强」。**