# inference-from-scratch

从零实现大模型推理的关键组件，并用**可复现的实验**验证性能瓶颈。

本项目分两条线：

1. **实现侧**：不依赖框架，从零写 Transformer 组件、nanoGPT、KV Cache
2. **测量侧**：在真实推理服务（vLLM）上做系统性压测，用数据定位瓶颈

所有实验都有原始数据、脚本和图表，图表由 `docs/generate_figures.py` 一键从数据生成。

---

## 核心发现

| 发现 | 数据 | 出处 |
|---|---|---|
| decode 是**显存带宽受限**，prefill 是**算力受限** | 权重量化让 TPOT 降 52%，TTFT 仅降 4% | [报告二](docs/experiment_report_02_quantization.md) |
| 上下文超过 ~16K 后，KV Cache 体积超过模型权重 | 16K 时 KV 3.67 GB vs 权重 3.0 GB | [报告一](docs/experiment_report_01_benchmark.md) |
| **FP8 KV 的质量代价是 int4 权重量化的 3 倍** | PPL +20.3% vs +6.9% | [报告四](docs/experiment_report_04_precision.md) |
| 量化组合的最优切换点在 4K–8K 上下文 | 短上下文权重-only 更快，长上下文双量化更快 | [报告三](docs/experiment_report_03_kv_quantization.md) |
| **TPOT 比值跨硬件恒定**，据此可反推带宽 | 4080/4090 比值 1.315（跨 2K–16K 偏差 <0.5%） | [报告六](docs/experiment_report_06_cross_gpu.md) |
| Prefix Caching 的收益**有理论上限** | 斜率比 ≈ 6.2×，16K 前缀实测 4.71× | [报告五](docs/experiment_report_05_prefix_caching.md) |
| 尾延迟极紧，但**压测必须在饱和状态下做** | P99/P50 = 1.03；未饱和时结论会反转 | [报告七](docs/experiment_report_07_latency_scheduling.md) |

---

## GPU kernel 线（2026-12，西电超算 RTX 4090）

从零写 Triton kernel → PagedAttention decode → Qwen2.5-7B 端到端 → CUDA C++ 重写。

| 报告 | 内容 | 关键数字 |
|---|---|---|
| [报告九](docs/experiment_report_09_triton_kernels.md) | Triton tutorial 01–05 + PagedAttention decode v1→v3 | decode 400.9 → 62.2 µs（6.45×）；显存 O(N²)→O(N) 32.6× |
| [报告十](docs/experiment_report_10_end_to_end_qwen.md) | 把 kernel 接进 Qwen2.5-7B | 32K context TPOT 24.10 → 20.00 ms（−17%）；token 17/17 |
| [报告十一](docs/experiment_report_11_cuda_paged_decode.md) | CUDA C++ 重写 | v1 2.09× 慢 → cp.async 双缓冲后 62.0 µs，与 Triton 持平 |
| [报告十二](docs/experiment_report_12_vllm_paged_attention.md) | vLLM 0.6.6 paged attention 对标 | 同一 shape 下仍快 1.10–1.84×（B=8 L=4096：62.6 vs 69.0 µs）|
| [报告十三](docs/experiment_report_13_chunked_prefill.md) | Chunked Prefill 实验 + Tensor Core roofline | 4000-token prefill：decode 尖峰 377.6→54.6 ms；OI=6 → memory-bound |

---

## 目录结构

```
.
├── bench/                         压测脚本（客户端，通过 HTTP 访问 vLLM）
│   ├── bench.py                   并发扫描 / 上下文扫描
│   ├── ppl.py                     跨精度困惑度对比
│   ├── prefix_cache.py            Prefix Caching 单点 A/B
│   ├── prefix_sweep.py            Prefix Caching 前缀长度扫描
│   ├── latency_pct.py             延迟分布 P50/P90/P95/P99
│   ├── batching.py                静态批处理 vs 连续批处理
│   └── README.md                  实验流程与踩坑记录
│
├── docs/                          实验报告与图表
│   ├── experiment_report_01_benchmark.md          并发/上下文
│   ├── experiment_report_02_quantization.md       权重量化
│   ├── experiment_report_03_kv_quantization.md    KV 量化
│   ├── experiment_report_04_precision.md          量化精度代价
│   ├── experiment_report_05_prefix_caching.md     Prefix Caching
│   ├── experiment_report_06_cross_gpu.md          跨硬件验证
│   ├── experiment_report_07_latency_scheduling.md 尾延迟与调度
│   ├── kv_cache_memory.md                         KV Cache 显存手算
│   ├── kv_cache_memory.py                         手算的自动验证（8/8 通过）
│   ├── tensor_flow.md                             张量形状全流程
│   ├── tensor_flow.html                           同上，可视化版
│   ├── demo_differential_test.py                  差分测试演示（注入 2 个 bug）
│   ├── generate_figures.py                        一键生成全部图表
│   └── figures/                                   20 张图（PNG）
│
├── model.py                       从零实现的 Transformer 组件
├── test_model.py                  29 个属性/单元/差分测试（全部通过）
├── nanogpt.py                     完整字符级 GPT + 训练循环
├── nanogpt_kvcache.py             带 KV Cache 的版本 + 差分测试
├── kv_cache.py                    KV Cache 参考实现
├── inspect_shapes.py              逐层打印张量形状的探针脚本
└── papers/                        12 篇关键论文
```

---

## 已完成的部分

### B 阶段：从零实现（100%）

| 组件 | 文件 | 验证方式 |
|---|---|---|
| LayerNorm / 多头注意力 / FFN / Block | `model.py` | `test_model.py` 29 个测试全通过 |
| 完整 nanoGPT + 训练 | `nanogpt.py` | 可训练、可生成 |
| KV Cache | `nanogpt_kvcache.py` | **差分测试**：与无缓存版本对比 logits，最大差 4.8e-7 |
| 显存计算 | `docs/kv_cache_memory.md` | 5 个模型手算 + 脚本自动验证 8/8 |
| 张量形状 | `docs/tensor_flow.md` | 逐层打印验证 |

**差分测试**是本项目的方法论核心：用一份"慢但显然正确"的参考实现，
对照"快但可能有 bug"的候选实现，比较**连续值（logits）**而非离散的 token。

### C 阶段：服务与测量（100%）

7 篇报告，全部含原始数据、脚本和可复现图表。详见 [docs/](docs/)。

---

## 复现方式

### 环境

| 项目 | 版本 |
|---|---|
| 推理框架 | vLLM 0.20.0 |
| PyTorch | 2.11.0+cu130 |
| GPU（报告一~五） | RTX 4080 32 GB |
| GPU（报告六、七） | RTX 4090 48 GB |
| 模型 | Qwen2.5-1.5B-Instruct（fp16 / GPTQ-Int8 / AWQ） |

### 跑一个实验

```bash
# 1. 启动服务
vllm serve /path/to/Qwen2.5-1.5B-Instruct \
    --served-model-name qwen2.5-1.5b \
    --host 0.0.0.0 --port 8000 --max-model-len 32768

# 2. 压测
pip install -r bench/requirements.txt
BENCH_MODEL=qwen2.5-1.5b BENCH_PORT=8000 python bench/bench.py --mode length
```

### 重新生成所有图表

```bash
python docs/generate_figures.py
# 输出到 docs/figures/
```

---

## 方法论说明

实验设计上有几个刻意的选择：

1. **固定输出长度**（`ignore_eos=True`）——使不同配置的 token 数可比，
   代价是尾延迟被低估（已在报告七中说明）
2. **差分测试而非结果比对**——比较连续值能捕捉微小的数值偏差
3. **每次测量 3 次取中位数**——压制单次抖动
4. **报告里公开记录踩过的坑**——预热不足、测量陷阱、公式误差来源等

其中报告七记录的"**压测必须在系统饱和状态下进行**"是一个典型的例子：
到达间隔从 0.15 s 改到 0.01 s，同一方案的结论从"慢一半"变成"快 48%"。

---

## 进行中

- **D 阶段**：阅读 vLLM 调度器源码，实现一个 PagedAttention 的 KV Cache 模拟器
  （不依赖 GPU，用于定量对比连续分配与分页分配的显存碎片）

---

## 参考

- 《Attention Is All You Need》
- 《Fast Transformer Decoding: One Write-Head is All You Need》(MQA)
- 《GQA: Training Generalized Multi-Query Transformer Models》(GQA)
- 《Efficient Memory Management for Large Language Model Serving with PagedAttention》(vLLM)
- 《Orca: A Distributed Serving System for Transformer-Based Generative Models》
- 《AWQ: Activation-aware Weight Quantization》
- 《GPTQ: Accurate Post-Training Quantization》

完整列表见 [papers/README.md](papers/README.md)
