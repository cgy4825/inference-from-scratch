"""
nanoGPT + KV Cache
==================

这个文件是 nanogpt.py 的「加了 KV Cache」版本。

阅读顺序建议（重要）
--------------------
1. 先看 CachedHead.forward  —— 整个 KV Cache 的核心，只有 5 处改动
2. 再看 CachedMultiHeadAttention.forward —— 每个头各有一份 cache
3. 再看 CachedBlock.forward  —— cache 透传
4. 最后看 CachedGPT.forward  —— 位置编码要按绝对位置取

三个最容易出错的地方（我用 ★ 标出来了）
----------------------------------------
★1  cache 沿【时间维】拼接，不是特征维
★2  prefill 和 decode 的 mask 完全不同
★3  位置编码要用【绝对位置】，不是从 0 开始

与 nanogpt.py 的唯一区别：多了一个 cache 参数在 forward 链路上传递。
模型结构、权重、训练方式完全不变。

用法
----
    python nanogpt_kvcache.py

它会做三件事：
    ① 差分测试：无 cache 和有 cache 的 logits 必须逐元素相同
    ② 性能对比：打印两种方式的耗时
    ③ 显存统计：打印 cache 实际占用，和公式对账
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

device = "cuda" if torch.cuda.is_available() else "cpu"

# ============================================================================
# 0. 配置（小模型，CPU 上也能跑）
# ============================================================================
n_layer, n_head, n_embd, block_size = 3, 4, 96, 128
dropout = 0.0
vocab_size = 65          # tinyshakespeare 的字符级词表大小

torch.manual_seed(1337)


# ============================================================================
# 1. 带 KV Cache 的单头注意力
# ============================================================================
class CachedHead(nn.Module):
    """单头自注意力 + KV Cache。

    KV Cache 的全部逻辑就在 forward 里。相对无缓存版本，只有 5 处改动，
    我在代码里用 [改动1] ~ [改动5] 标注了。
    """

    def __init__(self, n_embd, head_size, block_size, dropout=0.0):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, cache=None):
        """x: (B, T_new, n_embd)

        T_new 在两种场景下完全不同：
            prefill（处理 prompt）: T_new = prompt 长度（可能 > 1）
            decode （逐个生成）  : T_new = 1

        cache: None 或者 (K_past, V_past)
            K_past 形状: (B, T_past, head_size)
            V_past 形状: (B, T_past, head_size)

        返回: (out, (K_all, V_all))
            out    形状: (B, T_new, head_size)
            K_all  形状: (B, T_past + T_new, head_size)
        """
        B, T_new, C = x.shape

        q = self.query(x)              # (B, T_new, head_size)
        k_new = self.key(x)            # (B, T_new, head_size)
        v_new = self.value(x)          # (B, T_new, head_size)

        # ---------------------------------------------------------------
        # [改动1] ★1 把历史的 K/V 拼进来
        #
        # 注意 dim=1 —— 这是【时间维】(B, T, head_size) 里的 T。
        # 千万不要写 dim=-1（那是特征维），拼错了形状会变成 (B, T, 2*head_size)，
        # 后面的矩阵乘法全错，而且不报错，非常隐蔽。
        #
        # 如果是第一次调用（prefill），没有历史，直接用新的。
        # ---------------------------------------------------------------
        if cache is None:
            k = k_new
            v = v_new
        else:
            k_past, v_past = cache
            k = torch.cat([k_past, k_new], dim=1)      # (B, T_past+T_new, head_size)
            v = torch.cat([v_past, v_new], dim=1)

        T_all = k.shape[1]             # 当前能看到的总长度

        # ---------------------------------------------------------------
        # 注意力分数
        #
        # q 只有 T_new 行（decode 时是 1 行），k 有 T_all 行。
        # 所以 scores 是 (B, T_new, T_all) —— 不是方阵！
        # 这正是省计算的地方：不用算 T_all × T_all 的完整矩阵。
        # ---------------------------------------------------------------
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)   # (B, T_new, T_all)

        # ---------------------------------------------------------------
        # [改动2] ★2 mask 要区分 prefill 和 decode
        #
        # prefill (T_new > 1):
        #     query 的全局位置是 0..T_new-1（因为 T_past=0）
        #     第 i 个 query 只能看 key 的 0..i
        #     → 标准下三角 mask
        #
        # decode (T_new == 1):
        #     只有 1 个 query，它的全局位置是 T_past
        #     它能看 key 的 0..T_past（全部历史 + 自己）
        #     → 不需要 mask！全部可见
        #
        # 如果这里无脑套用下三角 mask，decode 时会把历史全部遮掉，
        # 结果就是"模型只能看到自己"，输出完全错误。
        # ---------------------------------------------------------------
        if T_new > 1:
            T_past = T_all - T_new
            # 一般化写法：query 全局位置 = T_past + i
            #             可以看 key j 满足  j <= T_past + i
            #             要 mask 掉  j > T_past + i
            # triu(diagonal=d) 会把  j >= i + d  的位置设为 True
            # 所以 d = T_past + 1
            mask = torch.triu(
                torch.ones(T_new, T_all, dtype=torch.bool),
                diagonal=1 + T_past,
            )
            wei = wei.masked_fill(mask, float("-inf"))

        wei = F.softmax(wei, dim=-1)   # 沿 key 方向归一化，每行和为 1
        wei = self.dropout(wei)

        # ---------------------------------------------------------------
        # [改动3] 用拼好的 v（含历史）做加权求和
        # ---------------------------------------------------------------
        out = wei @ v                  # (B, T_new, head_size)

        # ---------------------------------------------------------------
        # [改动4] 把新的 cache 返回出去，供下一步使用
        #
        # 注意返回的是 k 和 v（已经拼好历史的），不是 k_new / v_new。
        # 这样下一次调用直接拿这个继续拼，cache 会单调增长。
        # ---------------------------------------------------------------
        return out, (k, v)


# ============================================================================
# 2. 带 KV Cache 的多头注意力
# ============================================================================
class CachedMultiHeadAttention(nn.Module):
    """多头注意力 + KV Cache。

    每个头有【独立】的 cache（因为每个头有自己的 W_k / W_v）。
    所以 cache 是一个 list，长度 = n_head。
    """

    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__()
        assert n_embd % n_head == 0
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [CachedHead(n_embd, head_size, block_size, dropout) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, cache=None):
        """cache: None 或 list，长度 = n_head，每个元素是 (k, v)"""
        outputs = []
        new_cache = []

        for i, head in enumerate(self.heads):
            # 取出这个头自己的历史
            head_cache = None if cache is None else cache[i]
            out, head_new_cache = head(x, head_cache)
            outputs.append(out)
            new_cache.append(head_new_cache)

        # 各头结果沿特征维拼接，再过一个线性层融合
        out = torch.cat(outputs, dim=-1)      # (B, T_new, n_embd)
        return self.dropout(self.proj(out)), new_cache


# ============================================================================
# 3. 带 KV Cache 的 Block
# ============================================================================
class CachedBlock(nn.Module):
    """Pre-LN Block + cache 透传。

    注意：FFN 不需要 cache！
        因为 FFN 是 position-wise 的，每个 token 独立处理，
        新的 token 只算自己就行，不需要任何历史信息。
        只有注意力（需要看历史 K/V）才需要 cache。
    """

    def __init__(self, n_embd, n_head, block_size, dropout=0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.sa = CachedMultiHeadAttention(n_embd, n_head, block_size, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ffwd = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x, cache=None):
        # 注意力 + 残差（cache 在这里进出）
        attn_out, new_cache = self.sa(self.ln1(x), cache)
        x = x + attn_out

        # FFN + 残差（无 cache）
        x = x + self.ffwd(self.ln2(x))

        return x, new_cache


# ============================================================================
# 4. 带 KV Cache 的 GPT
# ============================================================================
class CachedGPT(nn.Module):
    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout=0.0):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.ModuleList(
            [CachedBlock(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, caches=None):
        """idx: (B, T_new)

        [改动5] ★3 位置编码必须用【绝对位置】
            无缓存时，每次传整个序列，位置总是 0..T-1，没问题。
            有缓存时，decode 只传 1 个 token，它的绝对位置是 T_past，
            如果还从 0 开始取位置编码，这个 token 就"以为自己是第一个字"，
            生成结果会彻底错乱。

            所以要从 caches 里推断出 T_past。
        """
        B, T_new = idx.shape

        # ★3 从 cache 推断当前位置偏移
        # caches 是 list（每层一个），caches[0] 是 (k, v)，k 的 dim=1 就是 T_past
        if caches is None or caches[0] is None:
            pos_start = 0
        else:
            # cache 是三层嵌套：
            #   caches[层号]          → 该层所有头的 cache（list）
            #   caches[层号][头号]     → (k, v) 元组
            #   caches[层号][头号][0]  → k 张量，形状 (B, T_past, head_size)
            # 所以 T_past 是 k 的第 1 维
            pos_start = caches[0][0][0].shape[1]

        assert pos_start + T_new <= self.block_size, \
            f"超出 block_size: {pos_start}+{T_new} > {self.block_size}"

        tok_emb = self.token_embedding_table(idx)                    # (B, T_new, C)
        positions = torch.arange(pos_start, pos_start + T_new, device=idx.device)
        pos_emb = self.position_embedding_table(positions)           # (T_new, C)
        x = tok_emb + pos_emb                                        # 广播成 (B, T_new, C)

        new_caches = []
        for blk, c in zip(self.blocks, caches if caches else [None] * len(self.blocks)):
            x, nc = blk(x, c)
            new_caches.append(nc)

        x = self.ln_f(x)
        logits = self.lm_head(x)                                     # (B, T_new, vocab)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss, new_caches

    # ------------------------------------------------------------------
    # 生成方式 A：无 cache（每次都重算整个前缀）
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate_naive(self, idx, max_new_tokens, greedy=True, temperature=1.0):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _, _ = self(idx_cond)               # ← 整个序列重算
            logits = logits[:, -1, :]
            nxt = self._pick(logits, greedy, temperature)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

    # ------------------------------------------------------------------
    # 生成方式 B：有 cache（prefill 一次 + 逐步 decode）
    # ------------------------------------------------------------------
    @torch.no_grad()
    def generate_cached(self, idx, max_new_tokens, greedy=True, temperature=1.0):
        # ---- 阶段 1：prefill ----
        # 把整个 prompt 一次喂进去，同时建立每一层的 cache
        logits, _, caches = self(idx, caches=None)
        logits = logits[:, -1, :]
        nxt = self._pick(logits, greedy, temperature)
        idx = torch.cat([idx, nxt], dim=1)

        # ---- 阶段 2：decode ----
        # 每步只喂【最新那一个 token】
        for _ in range(max_new_tokens - 1):
            logits, _, caches = self(idx[:, -1:], caches=caches)
            logits = logits[:, -1, :]
            nxt = self._pick(logits, greedy, temperature)
            idx = torch.cat([idx, nxt], dim=1)

        return idx

    def _pick(self, logits, greedy, temperature):
        """选下一个 token。greedy=True 用 argmax（确定性，方便对比）。"""
        if greedy:
            return logits.argmax(dim=-1, keepdim=True)
        probs = F.softmax(logits / temperature, dim=-1)
        return torch.multinomial(probs, num_samples=1)


# ============================================================================
# 5. 测试与验证
# ============================================================================
def differential_test(model, prompt, n_steps=20):
    """差分测试：逐步对比无 cache 和有 cache 的 logits。

    这是验证 KV Cache 实现是否正确的【唯一可靠方法】。

    为什么要比 logits 而不是最终文本？
        因为 logits 包含全部信息。如果 logits 有微小差异，
        在贪心采样下可能恰好选出同一个 token，掩盖了 bug。
        直接比 logits 才能发现"差一点点"的问题。
    """
    idx = prompt.clone()
    caches = None
    max_diff = 0.0

    for step in range(n_steps):
        # ---- 无 cache：整个序列重算 ----
        idx_cond = idx[:, -model.block_size:]
        logits_naive, _, _ = model(idx_cond)
        last_naive = logits_naive[:, -1, :]

        # ---- 有 cache ----
        if step == 0:
            logits_cached, _, caches = model(idx, caches=None)
        else:
            logits_cached, _, caches = model(idx[:, -1:], caches=caches)
        last_cached = logits_cached[:, -1, :]

        # ---- 比对 ----
        diff = (last_naive - last_cached).abs().max().item()
        max_diff = max(max_diff, diff)

        # 贪心采样出来的 token 也必须一致
        n1 = last_naive.argmax(-1, keepdim=True)
        n2 = last_cached.argmax(-1, keepdim=True)
        if not torch.equal(n1, n2):
            print(f"  ❌ step {step}: 选出的 token 不一致 {n1.item()} vs {n2.item()}")
            return max_diff, False

        idx = torch.cat([idx, n1], dim=1)

    return max_diff, True


def cache_memory_bytes(model, batch, seq_len):
    """按公式计算 KV cache 的字节数，用于和实际占用对账。"""
    b = 4                                     # fp32，每元素 4 字节
    # K 和 V 各一份 × 层数 × kv头数 × head维 × 长度 × batch × 字节
    return 2 * n_layer * n_head * (n_embd // n_head) * seq_len * batch * b


if __name__ == "__main__":
    print("=" * 70)
    print(f"设备: {device}")
    print(f"配置: {n_layer} 层 / {n_head} 头 / n_embd={n_embd} / block_size={block_size}")
    print("=" * 70)

    model = CachedGPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)
    print(f"参数量: {sum(p.numel() for p in model.parameters()):,}")

    # ------------------------------------------------------------------
    # ① 差分测试
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("① 差分测试：无 cache vs 有 cache")
    print("=" * 70)

    prompt = torch.randint(0, vocab_size, (2, 5), device=device)   # B=2, prompt 长度 5

    for n in [10, 30, 60]:
        diff, ok = differential_test(model, prompt, n_steps=n)
        status = "✅ 通过" if ok else "❌ 失败"
        print(f"  生成 {n:3d} 个 token: {status}   max|logits 差异| = {diff:.3e}")

    # ------------------------------------------------------------------
    # ② 性能对比
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("② 性能对比（同一个模型、同一个 prompt）")
    print("=" * 70)
    print(f"{'生成长度':>8} | {'naive (ms)':>11} | {'cached (ms)':>12} | {'加速比':>8}")
    print("-" * 52)

    for n in [16, 32, 64, 100]:
        t0 = time.perf_counter(); model.generate_naive(prompt, n); t1 = time.perf_counter()
        t2 = time.perf_counter(); model.generate_cached(prompt, n); t3 = time.perf_counter()
        tn, tc = (t1 - t0) * 1000, (t3 - t2) * 1000
        print(f"{n:>8} | {tn:>11.1f} | {tc:>12.1f} | {tn / tc:>7.2f}x")

    print("\n说明：模型很小 + Python 开销，所以加速比远低于理论值。")
    print("      理论加速比 ≈ (T_prompt×N + N²/2) / (T_prompt + N)，N=100 时约 50 倍。")

    # ------------------------------------------------------------------
    # ③ 显存对账
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("③ KV Cache 显存对账")
    print("=" * 70)

    B, T = 1, block_size
    x = torch.randint(0, vocab_size, (B, T), device=device)
    _, _, caches = model(x, caches=None)

    # 实际占用：把每层的 k、v 的字节数加起来
    actual = 0
    for layer_cache in caches:          # 遍历每一层
        for k, v in layer_cache:        # 再遍历这一层的每个头
            actual += k.numel() * k.element_size() + v.numel() * v.element_size()

    formula = cache_memory_bytes(model, batch=B, seq_len=T)

    print(f"  batch={B}, seq_len={T}, dtype=fp32")
    print(f"  公式计算: {formula:>10,} 字节  ({formula / 1024:.1f} KiB)")
    print(f"  实际统计: {actual:>10,} 字节  ({actual / 1024:.1f} KiB)")
    print(f"  对账结果: {'✅ 一致' if formula == actual else '❌ 不一致'}")

    print("\n  公式拆解（每一项的含义）:")
    print(f"    2            ×  # K 和 V 各一份")
    print(f"    {n_layer}            ×  # 层数（每层独立缓存）")
    print(f"    {n_head}            ×  # KV 头数")
    print(f"    {n_embd // n_head}           ×  # 每个头的维度")
    print(f"    {T}          ×  # 序列长度")
    print(f"    {B}            ×  # batch")
    print(f"    4            =  # fp32 每元素 4 字节")
    print(f"    {'-' * 30}")

    print("\n" + "=" * 70)
    print("到这里你应该能回答：")
    print("  1. cache 存的是什么？（每层、每个位置的 K 和 V）")
    print("  2. 为什么 prefill 和 decode 的 mask 不一样？")
    print("  3. 位置编码为什么必须用绝对位置？")
    print("  4. 显存公式每一项的含义？")
    print("=" * 70)
