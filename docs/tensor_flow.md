# 推理张量流程图

> B 阶段交付物之一（PDF 要求：输出一页结构图，标出 Q/K/V、attention weights、残差和 FFN）。
>
> **这一节不需要读新资料**——内容是 `nanogpt.py` + `model.py` 里已经实现的东西。
> 它的价值是：把"散落在代码里的形状"整理成一条完整的数据流，验证你是否真的理解。
>
> 撰写日期：2026-11-30

---

## 目录

1. [约定与配置](#1-约定与配置)
2. [整体数据流（prefill）](#2-整体数据流prefill)
3. [Block 内部详解](#3-block-内部详解)
4. [具体数值追踪](#4-具体数值追踪)
5. [prefill vs decode 的差异](#5-prefill-vs-decode-的差异)
6. [KV Cache 的生命周期](#6-kv-cache-的生命周期)
7. [三个形状不变量](#7-三个形状不变量)
8. [自测题](#8-自测题)
9. [画图检查清单](#9-画图检查清单pdf-要求)

---

## 1. 约定与配置

### 1.1 符号

| 符号 | 含义 |
|---|---|
| `B` | batch size |
| `T` | 输入序列长度（prefill 时 = prompt 长度；decode 时 = 1） |
| `T_past` | cache 中已有的位置数 |
| `T_all` | `T_past + T`，当前能看到的全部位置 |
| `C` | `n_embd`，模型宽度 |
| `H` | `n_head`，注意力头数 |
| `d_k` | `C / H`，每个头的维度 |
| `V` | `vocab_size` |

### 1.2 本文使用的具体配置（= 你的 nanoGPT）

```python
vocab_size  V = 65
n_embd      C = 96
n_head      H = 4
d_head      d_k = 96 / 4 = 24
n_layer     L = 3
block_size    = 128
dtype         = float32
```

---

## 2. 整体数据流（prefill）

**从用户输入的文字，到下一个字符的编号。**

```
【输入】文字 "hello"
   │
   │  ① encode()  查 stoi 字典
   ↓
idx                              (B, T)          int64
   │
   │  ② token_embedding_table  nn.Embedding(65, 96)
   ↓
tok_emb                          (B, T, C)       float32
   │
   │  ③ + position_embedding_table(arange(T))
   │     pos_emb 是 (T, C)，靠广播加到 (B, T, C)
   ↓
x                                (B, T, C)
   │
   │  ④ 过 L 个 Block（详见第 3 节）
   ↓
x                                (B, T, C)      ← 【形状守恒】
   │
   │  ⑤ ln_f  nn.LayerNorm(C)
   ↓
x                                (B, T, C)
   │
   │  ⑥ lm_head  nn.Linear(C, V)
   ↓
logits                           (B, T, V)      ← 【关键：第三维是词表大小】
   │
   │  ⑦ 只取最后一个位置  logits[:, -1, :]
   ↓
last_logits                      (B, V)
   │
   │  ⑧ softmax(dim=-1)
   ↓
probs                            (B, V)         和 = 1.0
   │
   │  ⑨ argmax 或 multinomial
   ↓
next_id                          (B, 1)         int64
   │
   │  ⑩ itos[next_id]
   ↓
【输出】文字
```

### ⚠️ 三个最容易搞错的形状

| 位置 | 易错点 | 正确 |
|---|---|---|
| `logits` | 以为是 `(B, T, T)` | **`(B, T, V)`**，第三维是词表 |
| `pos_emb` | 以为是 `(B, T, C)` | **`(T, C)`**，靠广播共享给整个 batch |
| `next_id` | 以为是标量 | **`(B, 1)`**，保留 batch 维 |

---

## 3. Block 内部详解

**这是整张图最核心的部分。** 注意 `★` 标出的 KV Cache 读写点。

```
输入 x                                (B, T_new, C)
  │
  ├──────────────────────────────────────────────┐
  │                                              │
  ↓ ① ln1  LayerNorm(C)                          │
  │                                              │
h                                     (B, T_new, C)
  │                                              │
  ├──→ Q_new = head_i.query(h)        (B, T_new, d_k)  ← 每头独立投影
  ├──→ K_new = head_i.key(h)          (B, T_new, d_k)
  ├──→ V_new = head_i.value(h)        (B, T_new, d_k)
  │                                              │
  │  ★★★ KV Cache 的两个关键动作 ★★★             │
  │                                              │
  │  【读取】K_past, V_past            (B, H, T_past, d_k)
  │  【写入】K_all = cat([K_past, K_new])  (B, H, T_all, d_k)
  │           V_all = cat([V_past, V_new])  (B, H, T_all, d_k)
  │                                              │
  ↓ ② 各头独立算完，按头拼接                    │
  │    （概念上等价于四维视角 (B, H, T, d_k)）    │
  │                                              │
Q_all                                 (B, H, T_new, d_k)   ← 注意是 T_new，不是 T_all
K_all                                 (B, H, T_all, d_k)
V_all                                 (B, H, T_all, d_k)
  │                                              │
  ↓ ③ scores = Q_all @ K_all^T / sqrt(d_k)       │
  │                                              │
scores                                (B, H, T_new, T_all)  ← 不是方阵！
  │                                              │
  ↓ ④ mask（仅 prefill 需要）                    │
  │     T_new > 1 时：masked_fill(上三角, -inf)  │
  │     T_new = 1 时：跳过（能看到全部历史）     │
  │                                              │
scores_masked                         (B, H, T_new, T_all)
  │                                              │
  ↓ ⑤ softmax(dim=-1)                            │
  │                                              │
★ attention weights                   (B, H, T_new, T_all)  ← PDF 要求标注的东西
  │                                              │
  ↓ ⑥ @ V_all                                    │
  │                                              │
out                                   (B, H, T_new, d_k)
  │                                              │
  ↓ ⑦ transpose(1,2) + reshape                   │
  │                                              │
out                                   (B, T_new, H*d_k) = (B, T_new, C)
  │                                              │
  ↓ ⑧ @ W_o  nn.Linear(C, C)                     │
  │                                              │
attn_out                              (B, T_new, C)
  │                                              │
  ↓ ⑨ (+) 残差 ①                                 │
  │     ←────────────────────────────────────────┘
  │
y                                     (B, T_new, C)
  │
  ├──────────────────────────────────────────────┐
  │                                              │
  ↓ ⑩ ln2  LayerNorm(C)                          │
  │                                              │
h2                                    (B, T_new, C)
  │                                              │
  ↓ ⑪ FFN 第一层  nn.Linear(C, 4C)               │
  │                                              │
h2                                    (B, T_new, 4C)   ← 升维 4 倍
  │                                              │
  ↓ ⑫ GELU                                       │
  │                                              │
h2                                    (B, T_new, 4C)
  │                                              │
  ↓ ⑬ FFN 第二层  nn.Linear(4C, C)               │
  │                                              │
ffn_out                               (B, T_new, C)    ← 降回
  │                                              │
  ↓ ⑭ (+) 残差 ②                                 │
  │     ←────────────────────────────────────────┘
  │
输出 x                                (B, T_new, C)  ← 【和输入完全同形状】
```

### 3.1 PDF 要求的四个标注点

| # | PDF 要求标注 | 在本文档的位置 |
|---|---|---|
| ① | **Q / K / V** | §3 的 ①② 两步（投影 + 拆头） |
| ② | **attention weights** | §3 的 ⑤（★ 标记处） |
| ③ | **残差** | §3 的 ⑨ 和 ⑭（两条 `(+)`） |
| ④ | **FFN** | §3 的 ⑪⑫⑬（升维 → GELU → 降维） |

### 3.2 ⚠️ 两种实现风格（这一节很重要）

**仓库里有两套写法，形状不同但数学等价。读代码时必须先确认是哪一套。**

#### 风格 A：per-head 投影（`nanogpt.py` / `nanogpt_kvcache.py`）

**每个头有自己的一套投影矩阵，形状 `(C, d_k)`。**

```python
class CachedHead(nn.Module):
    def __init__(self, n_embd, head_size, ...):
        self.key   = nn.Linear(n_embd, head_size, bias=False)   # (d_k, C)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

    def forward(self, x, cache=None):
        q = self.query(x)        # (B, T_new, d_k)   ← 直接就是 d_k
        k = self.key(x)          # (B, T_new, d_k)
        v = self.value(x)        # (B, T_new, d_k)
        ...
```

**组装方式：`nn.ModuleList` 里放 H 个 Head，各自算完再用 `cat` 拼。**

```python
class CachedMultiHeadAttention(nn.Module):
    def forward(self, x, cache=None):
        outs = [h(x) for h in self.heads]        # H 个 (B, T_new, d_k)
        out = torch.cat(outs, dim=-1)            # (B, T_new, H*d_k) = (B,T_new,C)
        return self.proj(out)                     # (B, T_new, C)
```

**没有 `view` + `transpose`，因为每个头本来就只处理自己那 `d_k` 维。**

#### 风格 B：大矩阵 + 切分（`model.py` / `kv_cache.py`）

**一个大矩阵 `(C, C)`，投影后切分。**

```python
self.W_q = torch.randn(C, C)

Q = x @ self.W_q                            # (B, T, C)
Q = Q.view(B, T, H, d_k).transpose(1, 2)    # (B, H, T, d_k)
```

#### 两者为什么等价

```
风格 B 的大矩阵按列切分：
    W_q[:, 0 : d_k]      = 头 0 的 W_0^Q     形状 (C, d_k)
    W_q[:, d_k : 2*d_k]  = 头 1 的 W_1^Q
    ...

所以 (x @ W_q) 的第 0..d_k-1 列  ==  x @ W_0^Q  ==  风格 A 里头 0 的输出
```

**数学上完全相同。风格 A 更贴近论文写法，风格 B 在 GPU 上通常更高效。**

#### 验证证据

`inspect_shapes.py` 的实际输出：

```
head0 Q_new                (1, 5, 24)     ← 风格 A：(B, T_new, d_k)
head0 K_new                (1, 5, 24)
head0 V_new                (1, 5, 24)
```

**注意是 24（= d_k），不是 96（= C）。** 如果你的代码打印出 96，那就是风格 B。

#### 四维视角只是"概念模型"

**本文档后面统一用 `(B, H, T, d_k)` 描述，因为这样便于分析。**
但你要知道：**在 `nanogpt_kvcache.py` 里，这个四维张量并不会真的被创建出来**——
它是 H 个 `(B, T, d_k)` 张量分别存在 Python list 里。

两种描述的对象是同一个计算结果，只是组织方式不同。

---

## 4. 具体数值追踪

**用你的 nanoGPT 的真实配置，把每个形状算出来。**

配置：`B=1, T=5（"hello"）, C=96, H=4, d_k=24, V=65, L=3`

### 4.1 Prefill 阶段

| 步骤 | 张量 | 形状 | 元素数 | dtype |
|---|---|---|---|---|
| ① | `idx` | (1, 5) | 5 | int64 |
| ② | `tok_emb` | (1, 5, 96) | 480 | float32 |
| ③ | `pos_emb` | (5, 96) | 480 | float32 |
| ③ | `x` | (1, 5, 96) | 480 | float32 |
| — | **Block 1 内部** | | | |
| ① | `ln1(x)` | (1, 5, 96) | 480 | |
| ① | `Q_new/K_new/V_new` | (1, 5, **24**) ×3（每头一份） | 1440 | 风格A |
| ② | `Q_all` | (1, 4, 5, 24) | 480 | |
| ② | `K_all` | (1, 4, 5, 24) | 480 | |
| ② | `V_all` | (1, 4, 5, 24) | 480 | |
| ③ | `scores` | (1, 4, 5, 5) | **100** | |
| ⑤ | `attn` | (1, 4, 5, 5) | **100** | |
| ⑥ | `out` | (1, 4, 5, 24) | 480 | |
| ⑦ | `out` | (1, 5, 96) | 480 | |
| ⑧ | `attn_out` | (1, 5, 96) | 480 | |
| ⑨ | `y` | (1, 5, 96) | 480 | |
| ⑪ | `h2` | (1, 5, **384**) | 1920 | ← 4 倍 |
| ⑬ | `ffn_out` | (1, 5, 96) | 480 | |
| ⑭ | `x` | (1, 5, 96) | 480 | |
| — | **Block 2、3 同上** | | | |
| ⑤ | `ln_f(x)` | (1, 5, 96) | 480 | |
| ⑥ | `logits` | (1, 5, **65**) | 325 | |
| ⑦ | `last_logits` | (1, 65) | 65 | |
| ⑧ | `probs` | (1, 65) | 65 | 和为 1 |
| ⑨ | `next_id` | (1, 1) | 1 | int64 |

### 4.2 注意 scores 的元素数

```
scores = (1, 4, 5, 5) = 100 个元素
```

**这 100 个数就是"位置 t 对位置 j 的注意力分数"。**

**当 T=128（block_size）时：**

```
scores = (1, 4, 128, 128) = 65,536 个元素
```

**→ 注意力矩阵是 T² 增长，这是 prefill 计算量大的根源。**

### 4.3 Prefill 之后的 cache

```
每层每个头：K (1, 5, 24)、V (1, 5, 24)

总张量数 = 3 层 × 4 头 × 2 (K和V) = 24 个
总字节数 = 2 × 3 × 4 × 24 × 5 × 1 × 4 = 11,520 字节 = 11.25 KiB
```

**（和显存公式一致：`2 × L × n_kv × d_head × T × B × b`）**

### 4.4 Decode 第 1 步（喂第 6 个 token）

| 步骤 | 张量 | 形状 | 变化 |
|---|---|---|---|
| ① | `idx_new` | (1, **1**) | 只 1 个 token |
| ③ | `pos_emb` | (**1**, 96) | **位置 = 5（绝对位置！）** |
| ③ | `x` | (1, 1, 96) | |
| ① | `Q_new` | (1, 1, **24**) | 每头一份 |
| ① | `K_new` | (1, 1, **24**) | 每头一份 |
| ★ | `K_all` | (1, 4, **6**, 24) | 5 → 6 |
| ★ | `V_all` | (1, 4, **6**, 24) | 5 → 6 |
| ③ | `scores` | (1, 4, **1**, **6**) | **1 行 × 6 列** |
| ⑤ | `attn` | (1, 4, 1, 6) | |
| ⑥ | `out` | (1, 4, 1, 24) | |
| ⑦ | `out` | (1, 1, 96) | |
| ⑪ | `h2` | (1, 1, 384) | |
| ⑬ | `ffn_out` | (1, 1, 96) | |
| ⑥ | `logits` | (1, **1**, 65) | **只有 1 个位置** |

### 4.5 Prefill vs Decode 的形状对比（同一个位置上的差别）

| 张量 | Prefill (T_new=5) | Decode (T_new=1, T_past=5) |
|---|---|---|
| `x` | (1, 5, 96) | (1, 1, 96) |
| `Q_all` | (1, 4, 5, 24) | (1, 4, 1, 24) |
| `K_all` | (1, 4, 5, 24) | (1, 4, 6, 24) |
| `scores` | (1, 4, **5, 5**) | (1, 4, **1, 6**) |
| `logits` | (1, **5**, 65) | (1, **1**, 65) |
| 需要 mask | ✅ 需要 | ❌ 不需要 |

---

## 5. prefill vs decode 的差异

**同一段 forward 代码，靠 `T_new` 的取值区分两种模式。**

| 项目 | Prefill | Decode |
|---|---|---|
| `T_new` | prompt 长度（可能 > 1） | **1** |
| 输入 `idx` | (B, T_prompt) | (B, 1) |
| cache 参数 | `None` | 有（上一轮的） |
| 位置编码范围 | `arange(0, T)` | `arange(T_past, T_past+1)` |
| cache 输入 | 无 | K/V 的 `(B,H,T_past,d_k)` |
| cache 输出 | `(B,H,T,d_k)` | `(B,H,T_past+1,d_k)` |
| 需要 causal mask | ✅ **需要** | ❌ **不需要** |
| `scores` 形状 | (B,H,T,T) 方阵 | (B,H,1,T_all) 一行 |
| `logits` 有意义的位 | 最后一个 | 唯一一个 |
| 建/用 cache | **建** | **用 + 追加** |

### 5.1 为什么 decode 不需要 mask（关键）

```
decode 时 T_new = 1，只有【一个】query。
它的全局位置是 T_past，它能看到的 key 是 0..T_past（全部历史 + 自己）。
→ 全部可见，不需要遮任何东西。
```

**如果误加 mask（用 `diagonal=1`）会怎样：**

```
mask 会把 key index >= 1 的全部遮掉
→ 只剩第 0 个 key 可见
→ 模型永远只能看第一个字
→ 输出完全错误，但形状全对（极难发现）
```

---

## 6. KV Cache 的生命周期

```
时间轴 ────────────────────────────────────────────→

      │ prefill │ dec1 │ dec2 │ dec3 │ ... │ decN │
──────┼─────────┼──────┼──────┼──────┼─────┼──────┤
cache │  ？→T   │ T→T+1│ +1   │ +1   │     │  +1  │
位置数 │    5    │  6   │  7   │  8   │     │ 5+N  │
──────┴─────────┴──────┴──────┴──────┴─────┴──────┘
       建立       追加   追加   追加          追加
```

### 6.1 张量数量（你的配置）

```
层数 3 × 头数 4 × (K和V) 2 = 24 个张量

每个张量的形状： (B, T_all, d_k) = (1, T_all, 24)
```

### 6.2 嵌套结构（代码里的三层索引）

```
caches[层号]                  → 这一层所有头的 cache（Python list，长度 = H）
caches[层号][头号]             → (K, V) 元组
caches[层号][头号][0]          → K 张量，(B, T_all, d_k)
caches[层号][头号][0].shape[1] → T_all  ← 位置偏移就靠这个推断
```

---

## 7. 三个形状不变量

**这张图里必须成立的三条，可以用来快速检查实现对不对。**

### 不变量 ①：Block 输入输出形状完全相同

```
Block: (B, T, C) → (B, T, C)
```

**这是"可以堆任意多层"的前提。**

### 不变量 ②：Q 的时间维是 T_new，K/V 的时间维是 T_all

```
Q_all:  (B, H, T_new, d_k)
K_all:  (B, H, T_all,  d_k)      T_all = T_past + T_new
V_all:  (B, H, T_all,  d_k)

scores: (B, H, T_new, T_all)     ← 非方阵
```

**如果 scores 是方阵，说明你把 Q 也算成 T_all 了 —— 那就等于没省计算。**

### 不变量 ③：logits 的第三维永远是 vocab_size

```
logits: (B, T_new, V)     永远不是 (B, T_new, T_new)
```

**这是初学者最常见的误判。**

---

## 8. 自测题

**先不看上面，自己在纸上画一遍，再对照。**

### 题 1
配置 `B=2, T=7, C=96, H=4, V=65`，prefill 之后：
- `logits` 的形状？
- `scores` 的形状？

<details>
<summary>答案</summary>

```
logits: (2, 7, 65)
scores: (2, 4, 7, 7)
```
</details>

### 题 2
接着题 1，decode 第 1 步（T_past=7）：
- `Q_all` 形状？
- `K_all` 形状？
- `scores` 形状？
- 需要 mask 吗？

<details>
<summary>答案</summary>

```
Q_all:  (2, 4, 1, 24)
K_all:  (2, 4, 8, 24)
scores: (2, 4, 1, 8)
需要 mask 吗：不需要（单个 query 能看到全部历史）
```
</details>

### 题 3
FFN 第一个 Linear 是什么形状的矩阵？输出张量形状？

<details>
<summary>答案</summary>

```
nn.Linear(96, 384)  →  weight 形状 (384, 96)
输入  (B, T, 96)
输出  (B, T, 384)
```
注意 PyTorch 的 weight 是 `(out_features, in_features)`，和手写 `x @ W` 的 `(in, out)` 转置。
</details>

### 题 4（思考）
如果我把 `pos_start` 写死成 0（decode 时也从位置 0 取位置编码），
**形状会不会报错？** 为什么？

<details>
<summary>答案</summary>

**形状不会报错。**
因为 `pos_emb` 取出 `(1, 96)`，和 `tok_emb` 的 `(1, 1, 96)` 广播相加完美匹配。
**但语义完全错了**——模型会认为当前 token 是序列的第 0 个字符，输出彻底错误。
**这类"形状对但结果错"的 bug，只有差分测试能抓住。**
</details>

---

## 9. 画图检查清单（PDF 要求）

**如果你要手画一页图，必须包含以下要素：**

- [ ] 输入 `idx` 的形状和 dtype
- [ ] token embedding 和 position embedding 的**形状差异**（(T,C) vs (B,T,C)）
- [ ] **Q/K/V 的三个投影**，并标明是 per-head 投影（直接到 d_k）还是大矩阵切分（先到 C 维）
- [ ] **拆头操作**（view + transpose），标出前后形状
- [ ] **Q 的时间维是 T_new，K/V 是 T_all**（这个区别是 KV Cache 的核心）
- [ ] **scores 的形状**（B, H, T_new, T_all），并标注"非方阵"
- [ ] **causal mask** 在哪一步、什么情况下需要
- [ ] **attention weights** 张量（PDF 明确要求标注）
- [ ] **加权求和 @ V** 得到什么形状
- [ ] **拼回头 + @ W_o**
- [ ] **残差 ①**（注意力那条）
- [ ] **ln2 + FFN 的 4 倍升维和降维**
- [ ] **残差 ②**（FFN 那条）
- [ ] **ln_f + lm_head** → logits
- [ ] **logits 第三维是 vocab_size**
- [ ] **KV Cache 的写入点**（cat 那一步）
- [ ] **KV Cache 的读取点**（cat 时拼的历史）
- [ ] **prefill 和 decode 在哪些地方不同**（可另附小表）

---

## 附：和代码的对应

| 本文档章节 | 对应代码 |
|---|---|
| §2 整体数据流 | `nanogpt_kvcache.py` 的 `CachedGPT.forward` |
| §3 Block 内部 | `CachedBlock.forward` + `CachedMultiHeadAttention.forward` + `CachedHead.forward` |
| §4 数值追踪 | 用 `inspect_shapes.py` 打印验证 |
| §5 prefill vs decode | `generate_naive` vs `generate_cached` |
| §6 cache 生命周期 | `CachedHead.forward` 的 `torch.cat(..., dim=1)` |
| §7 形状不变量 | `test_model.py` 里的形状断言 |
