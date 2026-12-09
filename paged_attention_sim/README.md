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

| 名称 | 说明 |
|---|---|
| `basic` | 6 个请求，prompt 16 token（1 块）→ max_len 64（4 块） |
| `burst` | 6 个请求同时到达，观察 waiting 队列排队 |
| `longctx` | 2 个请求、每个需 12 块，观察大请求吃满块池 |

**都保证峰值需求 ≤ 容量**——本版还没有抢占，超容量会卡死（见下）。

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
| P1 | 不变量测试：每步验证 `num_free + allocated == num_blocks` |
| P1 | 对照真实 vLLM：用报告一实测的 28,672 B/token 校验块容量 |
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
