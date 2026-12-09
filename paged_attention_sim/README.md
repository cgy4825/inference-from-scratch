# PagedAttention KV Cache 模拟器

把 vLLM 的 KV Cache 管理拆成**四个组件**模拟出来，并做成可交互的仪表盘，
用来回答一个问题：

> **一个请求进来到完成，这四个组件各自做了什么、状态怎么变、数据怎么流？**

---

## 四个组件与它们的职责

| 组件 | 职责 | 关键状态 |
|---|---|---|
| **Scheduler** | 三个队列：waiting / running / finished。<br>每轮决定接纳谁、谁生成 token | 队列内容 |
| **KVCacheManager** | 为请求申请块、记录占了几块、释放时归还 | 每个请求 → 物理块列表 |
| **BlockPool** | 一堆等大的物理块，管理空闲块 | 空闲栈、每块的 ref_cnt 与已存 token 数 |
| **BlockTable** | 每个请求一张表：逻辑块序号 → 物理块号 | 映射表 |

**PagedAttention 的核心就在 BlockTable**：模型看到的逻辑块是连续的，
实际物理块可以不连续，靠这张表翻译。

---

## 一次请求的完整生命周期

```
① 到达        Scheduler.waiting.append(req)
                 ↓
② 被接纳      Scheduler.schedule() 选中
              → KVCacheManager.allocate_slots(req, prompt_len)
              → BlockPool.get_new_blocks(n) 返回物理块号
              → BlockTable[req] = [b0, b1, ...]，每块 ref_cnt += 1
                 ↓
③ 逐 token    每轮 decode：需要的块数增加时才再申请 1 块
                 ↓
④ 完成        KVCacheManager.free(req) → BlockPool 收回 → BlockTable 删除
```

**每一步都会产生一组事件，记录"谁调用了谁"。这就是仪表盘里"本步数据流"面板的内容。**

实例（`basic` 场景第 0 步的真实输出）：

```
[到达] req0 到达 (prompt=16, max_len=64) → Scheduler.waiting
[接纳] BlockPool.get_new_blocks(1) → 物理块 [23]；BlockTable[0] 现指向 [23]
[接纳] Scheduler 接纳 req0：waiting → running
[扩块] BlockPool.get_new_blocks(1) → 物理块 [22]；BlockTable[0] 现指向 [23, 22]
[生成] req0 生成第 1 个 token（序列长度 17/64），顺带申请新块 [22]
```

---

## 快速开始

```bash
# 在仓库根目录
python -m paged_attention_sim.run_demo                # 生成仪表盘
python -m paged_attention_sim.run_demo --print-trace  # 同时在终端打印数据流
```

生成 `paged_attention_sim/out/demo.html`，**用浏览器打开**。

**播放器操作：**

| 操作 | 方式 |
|---|---|
| 播放 / 暂停 | 按钮，或**空格键** |
| 单步前后 | 按钮，或 **← / → 键** |
| 调速 | 右上角下拉（0.5× – 4×） |
| 跳到任意帧 | 拖动进度条 |

---

## 仪表盘的六个面板

| 面板 | 看什么 |
|---|---|
| **① Scheduler** | waiting / running / finished 三个队列的实时内容 |
| **② KVCacheManager** | 每个请求占了几块、具体是哪几个物理块 |
| **③ BlockPool** | 每块的 block_id、ref_cnt、已存 token 数、填充水位 |
| **④ BlockTable** | `L0→P23  L1→P22` 这样的映射明细 |
| **⑤ 本步数据流** | 这一步的完整调用链（到达/接纳/扩块/生成/完成） |
| **⑥ 指标** | 利用率、已分配块、内部碎片、已存 token、空闲块 |

**视觉编码：**

- 方块颜色 = 占用它的请求
- 方块内填充高度 = `已存 token / block_size`
- **有颜色但填充少 = 内部碎片**
- 深灰 `free` = 空闲块

---

## 目录结构

```
paged_attention_sim/
├── sim/
│   ├── core.py         # Block / BlockPool / BlockTable / KVCacheManager
│   │                   #   / Scheduler / Engine / Event / Snapshot
│   └── scenarios.py    # 预置场景 + 终端 trace 打印
├── viz/
│   └── player.py       # 把 Snapshot 序列渲染成自包含 HTML 仪表盘
├── run_demo.py         # 入口
├── out/demo.html       # 生成物（浏览器直接打开）
└── README.md
```

**`sim/` 不导入任何绘图库**，只输出 `Snapshot` 和 `Event`：

- 核心逻辑可以单测（`空闲块 + 已分配块 == 总数`），不用看图判断对错
- 可视化可以换（HTML → GIF → 终端），不影响核心
- 与真实系统一致：引擎产出 trace/metrics，UI 只消费

---

## 预置场景

| 名称 | 说明 | 对应论文 |
|---|---|---|
| `basic` | 基础分页，四阶段叙事 | Fig 6 / Fig 7 |
| `burst` | 同时到达，waiting 排队 | — |
| `longctx` | 大请求吃满块池 | — |
| `stress` / `stress_nopreempt` | 抢占开 / 关（后者死锁） | §4.5 |
| `stress_swap` | 抢占后用 swapping 恢复 | §4.5 / §7.3 |
| `heavy` | 高压力，频繁抢占 | — |
| `fig3_contiguous` / `fig3_paged` | 连续分配 vs 分页 | **Fig 3** |
| `prefix` / `noprefix` | 前缀共享（满块，无 CoW） | **Fig 8** |
| `prefix_partial` | 共享部分块 → 触发 CoW | Fig 8 分叉 |

**都保证峰值需求 ≤ 容量**——本版还没有抢占，超容量会卡死（见下）。

---

---

## 阶段叙事

59 帧如果没有结构，看的人会跟丢。所以从仿真数据里**自动检测**阶段边界
（不硬编码步数，换场景也适用）：

| 阶段 | 边界（由事件决定） | 看什么 |
|---|---|---|
| **① 加载期** | step 0 → 最后一次 `admit` | 请求到达、FCFS 接纳、首次分配块 |
| **② 增长期** | 最后一次 `admit` + 1 → 首次 `finish` − 1 | 所有请求并发生成，块逐块增长，块池被吃满 |
| **③ 释放期** | 首次 `finish` → 最后一次 `finish` | 完成请求归还块，空出的块被后到请求用上 |
| **④ 已清空** | 最后一次 `finish` + 1 | 块池恢复全空闲 |

**边界由事件决定的理由**：`admit` 标出"加载结束"，`finish` 标出"释放开始"，
这是仿真语义里真实存在的转折点，而不是拍脑袋切段。

`basic` 场景的实际划分：

```
阶段1 加载期   11 帧  step 0..10
阶段2 增长期   36 帧  step 11..46    ← step 42 处空闲块归零（块池耗尽）
阶段3 释放期   11 帧  step 47..57
阶段4 已清空    1 帧  step 58
```

**动画里还会在"块池最紧张"的那一帧加一句提示**（`← 块池最紧张的这一刻：
只剩 0 个空闲块，已分配 24 个`）。

### 「下一个变化」按钮

增长期有 36 帧，但大部分帧里除了 token 计数在涨，没有结构性变化。
按这个按钮会跳到下一个发生了 `arrive / admit / grow / finish` 的帧。

`basic` 场景 59 帧里只有 24 帧有结构变化，所以只需按 23 次就能看完整个故事。

---

---

## Fig 3 对比模式：连续分配 vs 分页分配

论文 Fig 3 画的是"现有系统的三种浪费"。要复现它，必须区分两个长度：

```
max_len     请求【预留】的长度（现有系统按这个占空间）
target_len  请求【实际】会生成到的长度（真实需求）

max_len − target_len = 内部碎片
```

### 怎么跑

```bash
python -m paged_attention_sim.run_demo --scenario fig3_contiguous
python -m paged_attention_sim.run_demo --scenario fig3_paged
```

生成两个文件，用浏览器并排打开对比：

- `out/demo_fig3_contiguous.html` —— 现有系统（预留连续块）
- `out/demo_fig3_paged.html` —— vLLM（按需分页）

### 实测对比

场景：24 块 × 16 token = 384 token 容量，9 个请求，
每个预留 64 token（4 块）但实际只用 32 token（2 块）。

| 指标 | 连续分配 | 分页分配 |
|---|---:|---:|
| 完成请求数 | 9 | 9 |
| **峰值并发** | **6** | **8** |
| 峰值已分配块 | 24 | 16 |
| **峰值内部碎片** | **252 token** | **64 token** |
| 最后完成步 | 35 | 31 |

**结论：同样 384 token 容量，连续分配浪费的内部碎片是分页的约 4 倍，
直接导致峰值并发少 2 个。**

这就是论文 Fig 3 想说明的事：不是显存不够，是**预留式分配**用不掉。

---

---

## 前缀共享（Fig 8）

只共享**满块**——满块内容不会再变，可以安全地让多个请求指向同一物理块，
**不需要 CoW**。这与论文的描述一致。

### 怎么跑

```bash
python -m paged_attention_sim.run_demo --scenario prefix     # 共享
python -m paged_attention_sim.run_demo --scenario noprefix   # 不共享
```

### 实测对比

12 个请求，每个 prompt 48 token（3 块），max_len 96，共享前 32 token（2 个满块），
24 块池，开启抢占：

| 指标 | 不共享 | 共享前缀 |
|---|---:|---:|
| 完成请求数 | 12 | 12 |
| **峰值并发** | **6** | **11** |
| **峰值最大 ref_cnt** | 1 | **12** |
| **复用命中块数** | 0 | **54** |
| 抢占次数 | 7 | 16（升高） |
| 总步数 | 194 | 178 |

**动画里能直接看到的效果（step 9）：**

```
P22: ref=10    P23: ref=10          ← 两个前缀块被 10 个请求共用

req0 → [23, 22, 21, 20]
req1 → [23, 22, 19, 18]             ← L0/L1 指向同一批物理块
req2 → [23, 22, 17, 16]             ← 后面的块各自独立
```

### ⚠️ 一个反直觉的结果

**共享后抢占次数反而升高了（7 → 16）。**

原因：共享让更多请求能被接纳（峰值并发 6 → 11），**竞争也随之加剧**。
所以共享的收益不是"减少抢占"，而是**在同样显存下提高并发**——
代价是更激烈的资源竞争。

总步数仍略有下降（194 → 178），说明净效果是正面的。

---

## 三个功能与论文图号的对应

| 功能 | 命令 | 对应论文图 |
|---|---|---|
| 基础分页 | `--scenario basic` | Fig 6 / Fig 7 |
| 抢占 | `--scenario stress` / `stress_nopreempt` | §4.5 |
| 连续 vs 分页 | `--scenario fig3_contiguous` / `fig3_paged` | **Fig 3** |
| 前缀共享 | `--scenario prefix` / `noprefix` | **Fig 8** |

---

---

## 测试

```bash
python -m paged_attention_sim.tests.run_all
```

分两组：

### 一、不变量测试（每个场景的每一步都检查）

| # | 不变量 | 能抓出什么问题 |
|---|---|---|
| 1 | `空闲块 + 已分配块 == 总块数` | 块泄漏或重复分配 |
| 2 | `已存 token <= 已分配块容量` | 块表长度算错 |
| 3 | 每块 `ref_cnt >= 0` | 引用计数多减 |
| 4 | `ref>0` 的块数 == 已分配块数 | ref_cnt 与分配状态不一致 |
| 5 | **每块 ref_cnt == 有多少块表指向它** | **引用计数泄漏（前缀共享最容易出错的地方）** |
| 6 | 块表长度与序列长度匹配 | 分页/连续两种模式的块数计算 |
| 7 | 全部完成后所有块都归还 | 释放路径漏块 |

**结果：10 个场景全部通过，0 处违反。**

### 二、与真机数据校验

| # | 校验 | 结果 |
|---|---|---|
| 1 | 每 token 字节数（反推 vs 公式） | 4080: 差 0.017%，4090: 差 0.005% |
| 2 | 并发上限 = 总 token / max_model_len | 851,072 / 32,768 = **25.9727**，vLLM 日志报 **25.97** ✅ |
| 3 | 一个物理块的字节数 | 16 × 28,672 = **458,752 B = 448 KiB** |
| 4 | 模拟器自身的并发上限 | 256 块 / 65 块每请求 = 3，实测 **3** ✅ |

### 校验过程中发现的一个知识点

**第一版校验 4 用 prompt 长度算预期并发（得到 4），实测只有 3。**

原因：**vLLM 的 `Maximum concurrency for N tokens per request` 用的是
`max_model_len`（请求最终占满），不是 prompt 长度。**

请求接纳后立刻要第 65 块（prompt 1024 填满 64 块），把预留空间吃掉了，
所以真实并发是 `256 / 65 = 3`。

**这正是"为什么 vLLM 报的是最坏情况下的并发"** —— 它的分母是最终长度。

---

## 已知限制与下一步

### ⚠️ 没有抢占（preemption）

**如果所有请求的峰值需求之和超过物理块容量，分页分配会卡死**：
每个请求都长不大，谁也完不成。

这不是 bug——vLLM 论文 §4.5 的抢占机制正是为此存在：
块不够时把最晚到达的请求（FCFS）整批换出，让更早的请求继续。

| 优先级 | 任务 |
|---|---|
| **P0** | **实现抢占**：FCFS + 抢占最晚请求 + 重算/换出 |
| P0 | 前缀共享：靠 `ref_cnt` + BlockTable 相同块 + CoW（BlockPool 已留出接口） |
| ~~P1~~ | ~~不变量测试~~ **已完成**，见「测试」小节 |
| ~~P1~~ | ~~对照真实 vLLM~~ **已完成**，见「测试」小节 |
| ~~P1~~ | ~~前缀共享 / CoW / Swapping~~ **全部已实现** |
| P2 | 导出 GIF 供报告使用 |

### 为什么用 HTML 而不是 GIF

1. **GIF 无法暂停/单步**，而这里要看清每一步的状态变化
2. 零依赖，浏览器打开即可
3. 可提交进仓库，在 GitHub 上直接查看

---

## 与报告的关系

| 报告 | 关联点 |
|---|---|
| [报告一](../docs/experiment_report_01_benchmark.md) | KV Cache 每 token 28,672 字节 → 模拟器的物理基数 |
| [报告三](../docs/experiment_report_03_kv_quantization.md) | 每 token 字节数减半 → 容量翻倍的模拟 |
| [报告五](../docs/experiment_report_05_prefix_caching.md) | 前缀共享 = 两个 BlockTable 指向同一批物理块 |

**论文依据**：vLLM (SOSP'23) §4.1–§4.5
