# 配置审计：实验中未显式控制的默认行为

**日期**：2026-12-08（事后补记）
**背景**：7 篇报告的数据全部来自同一个 vLLM 实例。事后核查启动日志发现，有几项行为是 vLLM 的**默认值**，在实验设计时没有被显式控制和记录。

本文说明这些默认行为是什么、影响哪些结论、以及哪些结论仍然安全。

---

## 一、证据

**vLLM 0.20.0 的启动日志（从云端实例保存）：**

```
dtype=torch.bfloat16                    ← 不是 fp16
max_seq_len=32768
quantization=None
kv_cache_dtype=auto
enable_prefix_caching=True              ← 默认开启
enable_chunked_prefill=True             ← 默认开启
cudagraph_mode=FULL_AND_PIECEWISE
```

**实验里显式设定的参数只有：**

```
--max-model-len 32768
--gpu-memory-utilization 0.85
--kv-cache-dtype fp8        （部分实验）
--enable-prefix-caching      （报告五，后来发现这是默认值）
--no-enable-prefix-caching   （报告五的对照组）
```

**其余均为默认值，未记录。**

---

## 二、三项关键默认行为

### 2.1 dtype 实际是 `bfloat16`，不是 `fp16`

| 项目 | 内容 |
|---|---|
| 报告中的假设 | fp16 |
| 实际值 | `torch.bfloat16`（vLLM 依据模型 config 自动选择） |
| 影响 | **内存计算完全不受影响**（bf16 与 fp16 同为 2 字节，28,672 B/token 依然成立）<br>但"fp16"的称法不准确 |

**关于称法**：本文档发布前的 7 篇报告统一用 "fp16" 指代"未量化的原精度基线"。这个称法在量化文献中很常见（fp16 vs int8 vs int4），但严格来说实验用的是 bf16。

两者位宽相同，对本文所有内存/带宽结论无影响。

### 2.2 `chunked prefill` 默认开启

| 项目 | 内容 |
|---|---|
| 报告中的假设 | prefill 一次性把整个 prompt 算完 |
| 实际值 | 长 prompt 的 prefill 被切成多个 chunk，分散到多轮迭代 |
| 设计目的 | 避免长 prefill 阻塞已在运行请求的 decode（压低尾延迟） |
| 影响 | 报告一里 TTFT 随上下文的增长曲线，可能包含**分块调度开销**，而非纯 prefill 计算<br>报告五里 HIT 的 TTFT 随长度增长的斜率（0.0036 ms/字符），其来源需要重新审视 |

### 2.3 `prefix caching` 默认开启 + 重复使用同一条 prompt

| 项目 | 内容 |
|---|---|
| 报告中的假设 | 每次测量都是冷启动的 TTFT |
| 实际值 | `bench.py` 对同一个长度构造**完全相同**的 prompt，预热一次后再跑 3 次<br>→ **预热后的 3 次重复全部命中 prefix cache** |
| 影响 | 测得的 TTFT 是**热缓存值**，系统性低于冷启动 |

**注意区分两种"受影响"：**

- **绝对值的解释受影响**：报告的 TTFT 不能当作"首次请求的延迟"
- **相对比较仍然有效**：同一配置内的对比（并发扩展效率、跨硬件比值、量化前后对比）两边都是热缓存条件，差值仍然有意义

---

## 三、哪些结论安全，哪些需要修正

### ✅ 完全安全的结论

**decode 阶段只做"读权重 + 读 KV + 算一个 token"，不涉及 prefill，也不涉及 prefix cache。
因此所有基于 TPOT 的结论不受上述默认行为影响：**

| 结论 | 出处 |
|---|---|
| decode 是 memory-bound | 报告一、二 |
| 量化让 TPOT 降约 52%，TTFT 几乎不变 | 报告二 |
| int4 的 TPOT 加速 1.75–2.09× | 报告二 |
| KV 量化与权重量的最优组合交叉点在 4K–8K | 报告三 |
| **TPOT 比值跨硬件恒定（1.313–1.317）** | 报告六 |
| FP8 KV 的困惑度代价 +20.3% | 报告四（与硬件、调度无关） |
| 端到端 P99/P50 = 1.03–1.06 | 报告七（decode 主导） |

### 🟡 需要修正表述的结论

| 结论 | 问题 | 修正方式 |
|---|---|---|
| "TTFT 随上下文线性增长" | 含 chunked prefill 的分块调度开销 | 注明"在 chunked prefill 默认开启下测得" |
| "TTFT = 固定开销 + 斜率 × 长度" | 固定开销项可能含分块开销 | 同上 |
| "HIT 的 TTFT 斜率来自 tokenization + block table" | 也可能是分块调度 | 降级为"候选解释之一" |
| "fp16 模型" | 实际 bf16 | 注明实际 dtype 为 bf16 |

### 🔴 需要补测才能确定的

| 问题 | 补测方法 | 成本 |
|---|---|---|
| prefix cache 对 TTFT 的影响有多大 | 用 `--no-enable-prefix-caching` 重跑上下文扫描 | 约 15 min |
| chunked prefill 对 TTFT 的影响有多大 | 用 `--no-enable-chunked-prefill` 重跑 | 约 15 min |
| `max_num_batched_tokens` / `max_num_seqs` 的默认值 | 从启动日志 grep | 5 min |
| 两块改装卡的真实显存带宽 | `nvidia-smi -q -d CLOCK` 读显存频率，或带宽测试工具 | 10 min |
| 精确的 prompt token 数 | 脚本记录 `usage.prompt_tokens`（API 已返回，只是未保存） | 10 min（改代码） |

---

## 四、这件事的方法论价值

**这轮审计比"再读几千行源码"更有用，因为它回答的是一个不同的问题：**

```
源码阅读：vLLM 是怎么实现的？（读完知道大概）
配置审计：我的数据是在什么条件下产生的？（之前不知道）
```

**后者直接决定已有数据的可信度，也决定了在面试中能否守住自己的数字。**

**一个可以讲的故事：**

> "我后来做了配置审计，发现 vLLM 默认开启了 chunked prefill 和 prefix caching。
> 这意味着我的 TTFT 测量是热缓存条件下的值，绝对值偏低。
> 但我的 TPOT 结论不受影响，因为 decode 阶段不涉及 prefill。
> 我把这一点补进了报告的局限章节，并计划用 A/B 对照补测。”

---

## 五、后续

| 优先级 | 动作 | 需要 GPU |
|---|---|---|
| P0 | 7 篇报告加入配置审计说明 | ❌ |
| P0 | 报告五 §5.5.2 的斜率解释降级 | ❌ |
| P1 | `--no-enable-prefix-caching` / `--no-enable-chunked-prefill` 两组 A/B 补测 | ✅ |
| P1 | 写**报告八：配置敏感性分析** | 半 |
| P2 | 用显存频率反推真实带宽 | ✅ |
