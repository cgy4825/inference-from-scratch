# bench — vLLM 推理性能实验脚本

本目录是 C 阶段（服务与测量）用到的全部压测脚本。配套的七篇实验报告在
[`../docs/`](../docs/)，图表由 [`../docs/generate_figures.py`](../docs/generate_figures.py)
从原始数据自动生成。

| 脚本 | 用途 | 对应报告 |
|---|---|---|
| `bench.py` | 并发扫描 / 上下文扫描（TTFT、TPOT、吞吐） | 一、二、三、六 |
| `ppl.py` | 跨精度困惑度对比（量化的质量代价） | 四 |
| `prefix_cache.py` | Prefix Caching 单点 A/B | 五 |
| `prefix_sweep.py` | Prefix Caching 前缀长度扫描 | 五 |
| `latency_pct.py` | 延迟分布（P50/P90/P95/P99） | 七 |
| `batching.py` | 静态批处理 vs 连续批处理 | 七 |

---

## 环境准备

```bash
# 依赖很少，只有 aiohttp（外加 prefix_sweep 拟合时用 numpy）
pip install -r requirements.txt

# 启动服务（另开一个终端）
vllm serve /path/to/Qwen2.5-1.5B-Instruct \
    --served-model-name qwen2.5-1.5b \
    --host 0.0.0.0 --port 8000 \
    --max-model-len 32768
```

> **注意**：`vllm serve` 启动时会把显存按 `--gpu-memory-utilization`
> （默认 0.9）预分配走。若要同时跑多个服务，各实例的 util 之和不能超过 1，
> 否则后启动的会报
> `Free memory on device ... is less than desired GPU memory utilization`。

---

## 通用约定

### 服务地址通过环境变量切换

`bench.py` 用 `BENCH_PORT` / `BENCH_MODEL`，可以不改代码就压测不同精度的服务：

```bash
# fp16 基线（端口 8000）
BENCH_MODEL=qwen2.5-1.5b     BENCH_PORT=8000 python bench.py --mode length

# int4 量化（端口 8002）
BENCH_MODEL=qwen25-int4      BENCH_PORT=8002 python bench.py --mode length

# fp8 KV cache（端口 8003）
BENCH_MODEL=qwen25-fp16-fp8kv BENCH_PORT=8003 python bench.py --mode length
```

### 输出文件带 GPU 型号

`bench.py` 生成的文件名形如 `bench_length_RTX4090_qwen25-int4.csv`，
避免换硬件后同名覆盖（这是踩过的坑：早期版本只带模型名，
在 4080 和 4090 上跑出同名文件，前一份数据被覆盖了）。

### 三个固定测量条件

| 参数 | 取值 | 原因 |
|---|---|---|
| `temperature` | 0 | 贪心解码，消除采样方差 |
| `ignore_eos` | True | 固定输出长度，使不同配置的 token 数可比 |
| 重复次数 | 3，取中位数 | 压制单次抖动 |

---

## 各脚本的关键注意点

### bench.py

- **必须预热**。vLLM 首次处理某个 batch shape 时会捕获 CUDA graph，
  首轮 TTFT 可达正常值的 3 倍。脚本对每个配置先跑一次丢弃。
- 更严格的做法是让预热使用**与正式测量相同的 batch shape 与输出长度**——
  早期版本预热用 `(1 并发, 8 token)`，而正式测量是 `(8 并发, 64 token)`，
  导致每个配置的第一个点仍有系统性偏高。
- 解析流式响应时注意：vLLM 在 `stream_options.include_usage` 的最后一个块里
  返回 `"choices": []`，直接取 `[0]` 会 `IndexError`。

### ppl.py

- 必须让不同模型给**同一段 token 序列**打分，否则不可比。
- `prompt_logprobs` 的第 0 个元素是 `null`，要跳过。
- `logprob = -inf` 需过滤，但这会让不同模型跳过的 token 数不同
  （实测最多差 11 个），脚本会打印每样本实际使用的 token 数供判断。
- 困惑度只反映语言建模能力，**不代表推理或指令遵循能力**。

### prefix_cache.py / prefix_sweep.py

- **测缓存效果前必须重启服务**。prefix cache 有淘汰但不立即清空，
  服务跑久了"冷启动"会不冷（实测 MISS 从 364 ms 降到 207 ms）。
- 要做 A/B 对照，用 `--no-enable-prefix-caching` 关掉缓存重测。
- `prefix_sweep.py` 给每个长度的前缀加了唯一标签（`【场景L】`），
  保证各长度的第一个 block 哈希不同，测量互相独立。

### batching.py

- **必须让系统饱和**。场景 B 的墙钟时间包含请求到达的时间，
  若到达慢于处理速度，测出来的是客户端发送速率而不是服务端能力。
- 实测结论：间隔 0.15 s 时"连续批处理慢一半"（0.53×），
  间隔 0.01 s 时"快 48%"（1.48×）——**同一方案、相反结论**。
- 脚本会在到达跨度明显大于处理时间时打印警告。

---

## 实测环境参考

| 项目 | 配置 |
|---|---|
| GPU（报告一~五） | RTX 4080 32 GB（改装卡，标称 ~717 GB/s） |
| GPU（报告六、七） | RTX 4090 48 GB（改装卡，反推 ~943 GB/s） |
| 模型 | Qwen2.5-1.5B-Instruct（fp16 / GPTQ-Int8 / AWQ） |
| 推理框架 | vLLM 0.20.0 |
| PyTorch | 2.11.0+cu130 |

这些是实验记录，脚本本身不依赖特定硬件。
