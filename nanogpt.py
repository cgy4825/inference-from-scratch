"""
nanoGPT 精简版（字符级语言模型）
=================================

这份代码的目的是【阅读理解】，每个关键逻辑都写了"为什么"。

与你已有 model.py 的对应关系
----------------------------
    model.py 的 LayerNorm           ↔  nn.LayerNorm      （注意 eps 默认值不同！见注释）
    model.py 的 MultiHeadAttention  ↔  Head + MultiHeadAttention
    model.py 的 FeedForward         ↔  FeedForward
    model.py 的 Block               ↔  Block
    gpt.py   的 GPT                 ↔  GPT

最重要的写法差异（读代码时会一直遇到）
--------------------------------------
    model.py  :  x @ W_q        ，W_q 形状 (in_features, out_features)
    nn.Linear :  x @ W.T + b    ，weight 形状 (out_features, in_features)   ← 转置！

    所以两者等价的条件是：  my_W == linear.weight.T
    记住这条，以后加载 HuggingFace 权重时不会对不上形状。

用法
----
    python nanogpt.py

    · 有 NVIDIA GPU + CUDA 版 torch  → 自动用 GPU，训练几分钟
    · 只有 CPU                        → 自动缩小模型，训练 20~60 分钟
"""

import math
import os
import time
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================================================================
# 0. 设备与配置
# ============================================================================
# torch.cuda.is_available() 会检查「torch 是否装了 CUDA 版」+「机器是否有可用的 N 卡」
# 注意：装了 CPU 版 torch 的机器，即使有 N 卡，这个值也是 False
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[设备] {device}")
if device == "cuda":
    print(f"[设备] GPU 型号: {torch.cuda.get_device_name(0)}")

# 有 GPU 用大一点的配置；只有 CPU 就缩小，否则训练太慢
if device == "cuda":
    n_layer, n_head, n_embd, block_size, batch_size = 6, 6, 384, 256, 64
    max_iters = 3000
elif os.cpu_count() >= 16:          # 核心多的台式机 CPU
    n_layer, n_head, n_embd, block_size, batch_size = 4, 4, 128, 128, 32
    max_iters = 2000
else:                                # 笔记本 CPU
    n_layer, n_head, n_embd, block_size, batch_size = 3, 4, 96, 128, 32
    max_iters = 1500

dropout = 0.0          # 小模型、小语料，先不用 dropout（防过拟合留着后面调）
eval_interval = 200
eval_iters = 20
learning_rate = 3e-4

torch.manual_seed(1337)

# ============================================================================
# 1. 数据：字符级 tokenizer
# ============================================================================
DATA_URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/"
            "master/data/tinyshakespeare/input.txt")

# 断网时的兜底小语料（效果会差很多，仅保证代码能跑通）
FALLBACK_TEXT = """
To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die, to sleep,
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream. Ay, there's the rub,
For in that sleep of death what dreams may come,
When we have shuffled off this mortal coil,
Must give us pause. There's the respect
That makes calamity of so long life.
For who would bear the whips and scorns of time,
The oppressor's wrong, the proud man's contumely,
The pangs of despised love, the law's delay,
The insolence of office, and the spurns
That patient merit of the unworthy takes,
When he himself might his quietus make
With a bare bodkin? Who would fardels bear,
To grunt and sweat under a weary life,
But that the dread of something after death,
The undiscovered country from whose bourn
No traveller returns, puzzles the will
And makes us rather bear those ills we have
Than fly to others that we know not of?
Thus conscience does not make cowards of us all,
And thus the native hue of resolution
Is sicklied o'er with the pale cast of thought,
And enterprises of great pith and moment
With this regard their currents turn awry
And lose the name of action.
"""


def load_text():
    """优先下载 tinyshakespeare（1.1MB），失败则用内置小语料。"""
    try:
        req = urllib.request.Request(DATA_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            text = resp.read().decode("utf-8")
        print(f"[数据] 下载成功，{len(text):,} 个字符")
        return text
    except Exception as exc:
        print(f"[数据] 下载失败（{type(exc).__name__}: {exc}）")
        print(f"[数据] 改用内置小语料，{len(FALLBACK_TEXT):,} 个字符（生成质量会很差）")
        return FALLBACK_TEXT


text = load_text()

# 构造字符 ↔ 整数 的双向映射。
# 字符级 tokenizer 是最简单的一种：每个字符就是一个 token。
# 真实模型用 BPE / SentencePiece，词表几万到十几万，原理不同但接口一致。
chars = sorted(set(text))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}      # string -> int
itos = {i: ch for ch, i in stoi.items()}          # int -> string
encode = lambda s: [stoi[c] for c in s]
decode = lambda ids: "".join(itos[i] for i in ids)

print(f"[数据] 词表大小 vocab_size = {vocab_size}")

# 整个语料变成一个超长的 long 张量
data = torch.tensor(encode(text), dtype=torch.long)
n = int(0.9 * len(data))
train_data, val_data = data[:n], data[n:]


def get_batch(split):
    """随机切 batch_size 个长度为 block_size 的片段。

    x 是输入，y 是 x 向右平移一位（每个位置要预测下一个字符）。
    例如 x = [1,2,3,4]，y = [2,3,4,5]
    """
    d = train_data if split == "train" else val_data
    ix = torch.randint(len(d) - block_size - 1, (batch_size,))
    x = torch.stack([d[i:i + block_size] for i in ix])
    y = torch.stack([d[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


# ============================================================================
# 2. 模型
# ============================================================================
class Head(nn.Module):
    """单头自注意力。

    流水线：Q,K,V 投影 → QK^T 缩放 → causal mask → softmax → 加权求和 V
    """

    def __init__(self, n_embd, head_size, block_size, dropout=0.0):
        super().__init__()
        # bias=False 是 GPT 的惯例（很多实现省掉 QKV 的 bias）
        # nn.Linear(n_embd, head_size) 的 weight 形状是 (head_size, n_embd)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

        # register_buffer 的作用：把 tril 注册成「不参与梯度、但跟着模型走」的张量
        # 好处：调用 model.to('cuda') 时它会自动一起搬过去
        # 如果写成 self.tril = torch.tril(...) 普通属性，它不会跟着 cuda() 移动 -> 报错
        self.register_buffer(
            "tril", torch.tril(torch.ones(block_size, block_size))
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape                    # (batch, 序列长度, 特征维)

        k = self.key(x)                      # (B, T, head_size)
        q = self.query(x)                    # (B, T, head_size)

        # ① 打分：q·k 之后除以 sqrt(head_size)
        #    不除的话，head_size 越大点积越大 -> softmax 饱和 -> 梯度消失
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)   # (B, T, T)

        # ② 因果掩码：位置 t 只能看到 <= t 的位置
        #    tril 是下三角矩阵，`== 0` 得到上三角为 True，把上三角填成 -inf
        #    -inf 经过 softmax 后精确变成 0（e^-inf = 0）
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))

        # ③ softmax 归一化（沿最后一维 = key 方向）
        wei = F.softmax(wei, dim=-1)         # (B, T, T)，每行和为 1
        wei = self.dropout(wei)

        # ④ 用注意力权重对 V 加权求和
        v = self.value(x)                    # (B, T, head_size)
        return wei @ v                       # (B, T, head_size)


class MultiHeadAttention(nn.Module):
    """多头注意力：并行跑 n_head 个 Head，把结果拼起来再过一个线性层。

    为什么拼接后还要 proj？
        每个头只在自己的 head_size 子空间里工作，彼此独立。
        拼接后加一个 nn.Linear(n_embd, n_embd) 才能让不同头的信息真正融合。
    """

    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__()
        assert n_embd % n_head == 0, "n_embd 必须能被 n_head 整除"
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # 每个头输出 (B, T, head_size)，沿最后一维拼接 -> (B, T, n_embd)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """位置前馈网络：每个 token 独立过两层 MLP，token 之间不交流。

    n_embd -> 4*n_embd -> n_embd，这个 4 倍来自原论文 d_ff = 2048, d_model = 512。
    注意：FFN 的参数占了整个 Block 的约 2/3。
    """

    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),                       # GPT 用 GELU；原论文用 ReLU
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """Pre-LN 的 Transformer Block。

    对比 Post-LN（原始 Transformer）：
        Post-LN:  x = LN(x + f(x))     ← LN 挡在主干上，梯度要穿过它
        Pre-LN :  x = x + f(LN(x))     ← LN 只在支路入口，主干畅通

    主干上没有任何归一化，这是深层能训起来的关键。
    """

    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = MultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = FeedForward(n_embd, dropout)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))         # 注意力（token 之间通信）+ 残差
        x = x + self.ffwd(self.ln2(x))       # FFN（token 内部加工）+ 残差
        return x


class GPT(nn.Module):
    """完整的字符级 GPT。

    数据流：
        idx (B,T) ──embedding──> (B,T,C)
                  ──+位置编码──> (B,T,C)
                  ──N × Block──> (B,T,C)
                  ──ln_f──────> (B,T,C)     ← Block 之后还要一次 LN
                  ──lm_head───> (B,T,vocab) ← 每个位置对所有字符的分数
    """

    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout=0.0):
        super().__init__()
        self.block_size = block_size

        # 两套 embedding：一套给 token 身份，一套给位置
        # 注意：这里用的是【可学习】的位置嵌入（GPT-2 的做法），
        #      不是 model.py 里那种正弦/余弦固定编码。两者都行。
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)

        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )

        # 所有 Block 之后再做一次 LN（ln_f），把残差累积的数值尺度压回来
        self.ln_f = nn.LayerNorm(n_embd)

        # 输出头：把 n_embd 维映射成 vocab_size 维的分数
        self.lm_head = nn.Linear(n_embd, vocab_size)

        # 初始化：GPT-2 用 std=0.02 的正态分布
        # （如果用 PyTorch 默认初始化，深层残差网络的激活会随层数增长）
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        """idx: (B, T) 的 long 张量。

        返回 (logits, loss)：
            logits: (B, T, vocab_size)
            loss  : 标量（targets 为 None 时不计算）
        训练时需要 loss，推理时只要 logits。
        """
        B, T = idx.shape
        assert T <= self.block_size, f"序列长度 {T} 超过 block_size {self.block_size}"

        tok_emb = self.token_embedding_table(idx)                       # (B,T,C)
        pos_emb = self.position_embedding_table(
            torch.arange(T, device=idx.device)
        )                                                                # (T,C)
        x = tok_emb + pos_emb                                           # (B,T,C) 广播

        x = self.blocks(x)                                              # (B,T,C)
        x = self.ln_f(x)                                                # (B,T,C)
        logits = self.lm_head(x)                                        # (B,T,vocab)

        loss = None
        if targets is not None:
            # cross_entropy 要求 (N, C) 和 (N,)，所以要先把 B,T 两维摊平
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    @torch.no_grad()          # 生成不需要梯度，关掉能省很多显存和时间
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """朴素自回归生成。

        注意这一行：idx_cond = idx[:, -self.block_size:]
        因为位置编码表只有 block_size 行，超长会越界，所以要把上下文窗口截断。
        （真实模型用 RoPE 等相对位置编码就不需要截断）

        这里每一步都重新 forward 整个窗口 —— 这就是 KV Cache 要优化的地方。
        """
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature     # 只要最后一个位置的输出

            if top_k is not None:
                # top-k 采样：只保留概率最高的 k 个
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)   # (B,1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


# ============================================================================
# 3. 训练
# ============================================================================
model = GPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)
n_params = sum(p.numel() for p in model.parameters())
print(f"[模型] {n_layer} 层 / {n_head} 头 / n_embd={n_embd} / block_size={block_size}")
print(f"[模型] 参数量 {n_params:,}")

# AdamW 是 GPT 系列的标准优化器
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)


@torch.no_grad()
def estimate_loss():
    """在训练集和验证集上各评估若干 batch，取平均 loss。"""
    out = {}
    model.eval()                       # 切到推理模式（关掉 dropout）
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()                      # 切回训练模式
    return out


print("\n" + "=" * 66)
print("开始训练")
print("=" * 66)

t_start = time.perf_counter()
tokens_per_step = batch_size * block_size

for step in range(max_iters):
    # ---- 评估 ----
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss()
        elapsed = time.perf_counter() - t_start
        print(f"step {step:5d} | train {losses['train']:.4f} | "
              f"val {losses['val']:.4f} | {elapsed:6.1f}s")

    # ---- 一次训练迭代 ----
    xb, yb = get_batch("train")
    logits, loss = model(xb, yb)

    optimizer.zero_grad(set_to_none=True)   # 清空上一步的梯度（trick：set_to_none 更省）
    loss.backward()                         # 反向传播，算梯度
    optimizer.step()                        # 用梯度更新参数

total_time = time.perf_counter() - t_start
print(f"\n训练完成：{max_iters} 步，用时 {total_time:.1f}s")
print(f"吞吐约 {max_iters * tokens_per_step / total_time:,.0f} tokens/s")

# ============================================================================
# 4. 生成
# ============================================================================
print("\n" + "=" * 66)
print("生成样例")
print("=" * 66)

model.eval()
context = torch.zeros((1, 1), dtype=torch.long, device=device)   # 从字符 '\n' 开始
for temp in [0.5, 0.8, 1.0]:
    out = model.generate(context, max_new_tokens=400, temperature=temp, top_k=40)
    print(f"\n--- temperature = {temp} ---")
    print(decode(out[0].tolist()))

print("\n" + "=" * 66)
print("说明：")
print("  · temperature 越低越保守（重复多），越高越随机（容易跑飞）")
print("  · 生成是逐字符的，每个字符都要跑一次完整的 forward")
print("  · 这正是 KV Cache 想解决的问题：前面的 token 被重复计算了")
print("=" * 66)


# ============================================================================
# 5. 保存权重（训练是一次性的，存下来后面做 KV Cache 实验直接用）
# ============================================================================
ckpt = {
    "model": model.state_dict(),
    "config": dict(
        vocab_size=vocab_size, n_embd=n_embd, n_head=n_head,
        n_layer=n_layer, block_size=block_size, dropout=dropout,
    ),
    "stoi": stoi,
    "itos": itos,
}
torch.save(ckpt, "nanogpt_ckpt.pt")
print("\n[保存] 权重 + 配置 + 词表已写入 nanogpt_ckpt.pt")
print("[保存] 加载方式见文件末尾注释")
# [SAVE] 加载示例：
#   ckpt = torch.load("nanogpt_ckpt.pt", map_location=device)
#   cfg = ckpt["config"]
#   m = GPT(**cfg).to(device)
#   m.load_state_dict(ckpt["model"])
#   m.eval()
