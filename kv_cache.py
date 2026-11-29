"""KV Cache 实现与对比。

朴素生成：每生成一个 token，都把【整个前缀】重新过一遍所有层。
KV Cache：prefill 一次算完前缀，之后每步只喂 1 个 token，
          直接复用历史每层的 K、V。

核心验收：两种方式的生成结果【必须完全一致】（差分测试）。
"""
import time
import torch
import torch.nn.functional as F

from model import LayerNorm, positional_encoding


class CachedMHA:
    def __init__(self, d_model, heads):
        assert d_model % heads == 0
        self.d_model, self.heads = d_model, heads
        self.d_k = d_model // heads
        s = (1.0 / d_model) ** 0.5
        self.W_q = torch.randn(d_model, d_model) * s
        self.W_k = torch.randn(d_model, d_model) * s
        self.W_v = torch.randn(d_model, d_model) * s
        self.W_o = torch.randn(d_model, d_model) * s

    def __call__(self, x, cache=None):
        """x: (B, T_new, D)。cache: (K, V) 各 (B, H, T_past, dk)，首次为 None。
        返回 (out, new_cache)。
        """
        B, T_new, _ = x.shape
        H, dk = self.heads, self.d_k

        Q = (x @ self.W_q).view(B, T_new, H, dk).transpose(1, 2)
        K_new = (x @ self.W_k).view(B, T_new, H, dk).transpose(1, 2)
        V_new = (x @ self.W_v).view(B, T_new, H, dk).transpose(1, 2)

        if cache is None:
            K_all, V_all = K_new, V_new
        else:
            K_past, V_past = cache
            K_all = torch.cat([K_past, K_new], dim=2)     # 沿时间维拼接
            V_all = torch.cat([V_past, V_new], dim=2)

        T_all = K_all.shape[2]
        scores = Q @ K_all.transpose(-2, -1) / (dk ** 0.5)

        # 只有一次处理多个 token（prefill）时才需要 causal mask；
        # 解码单 token 时，它能看到的本来就只有过去，无需掩码。
        if T_new > 1:
            offset = T_all - T_new
            mask = torch.triu(
                torch.ones(T_new, T_all, dtype=torch.bool), diagonal=1 + offset
            )
            scores = scores.masked_fill(mask, float("-inf"))

        attn = F.softmax(scores, dim=-1)
        out = attn @ V_all
        out = out.transpose(1, 2).contiguous().view(B, T_new, self.d_model)
        return out @ self.W_o, (K_all, V_all)


class CachedBlock:
    def __init__(self, d_model, heads):
        self.ln1 = LayerNorm(d_model)
        self.attn = CachedMHA(d_model, heads)
        self.ln2 = LayerNorm(d_model)
        self.hidden = d_model * 4
        s = (1.0 / d_model) ** 0.5
        self.W1 = torch.randn(d_model, self.hidden) * s
        self.b1 = torch.zeros(self.hidden)
        self.W2 = torch.randn(self.hidden, d_model) * s
        self.b2 = torch.zeros(d_model)

    def __call__(self, x, cache=None):
        h, new_cache = self.attn(self.ln1(x), cache)
        x = x + h
        f = F.gelu(x @ self.W1 + self.b1)
        x = x + f @ self.W2 + self.b2
        return x, new_cache


class CachedGPT:
    def __init__(self, vocab_size, d_model, heads, n_layers, max_T):
        self.vocab_size = vocab_size
        self.max_T = max_T
        self.tok_emb = torch.randn(vocab_size, d_model) * 0.02
        self.pos_emb = positional_encoding(max_T, d_model)
        self.blocks = [CachedBlock(d_model, heads) for _ in range(n_layers)]
        self.ln_f = LayerNorm(d_model)
        self.lm_head = torch.randn(d_model, vocab_size) * 0.02

    def _embed(self, idx, pos_start=0):
        T = idx.shape[1]
        return self.tok_emb[idx] + self.pos_emb[pos_start:pos_start + T].unsqueeze(0)

    @torch.no_grad()
    def generate_naive(self, idx, n_new):
        """无缓存：每步重算全部前缀。用 argmax 保证确定性，方便对比。"""
        for _ in range(n_new):
            x = self._embed(idx)
            for blk in self.blocks:
                x, _ = blk(x, None)
            logits = self.ln_f(x) @ self.lm_head
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            idx = torch.cat([idx, next_id], dim=1)
        return idx

    @torch.no_grad()
    def generate_cached(self, idx, n_new):
        """有缓存：prefill 一次，之后每步只处理 1 个新 token。"""
        # ---- prefill：把整段 prompt 一次算完，建立缓存 ----
        x = self._embed(idx, 0)
        caches = [None] * len(self.blocks)
        for i, blk in enumerate(self.blocks):
            x, caches[i] = blk(x, None)
        logits = self.ln_f(x) @ self.lm_head
        next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, next_id], dim=1)

        # ---- decode：每次只喂 1 个 token ----
        for _ in range(n_new - 1):
            pos = idx.shape[1] - 1
            x = self._embed(idx[:, -1:], pos)
            for i, blk in enumerate(self.blocks):
                x, caches[i] = blk(x, caches[i])
            logits = self.ln_f(x) @ self.lm_head
            next_id = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


if __name__ == "__main__":
    torch.manual_seed(0)

    VOCAB, D, H, L, MAXT = 26, 64, 4, 4, 512
    model = CachedGPT(VOCAB, D, H, L, MAXT)

    prompt = torch.randint(0, VOCAB, (1, 8))

    print("=" * 60)
    print("① 差分测试：两种生成方式结果必须完全一致")
    print("=" * 60)
    for n in [10, 30, 60]:
        a = model.generate_naive(prompt, n)
        b = model.generate_cached(prompt, n)
        same = torch.equal(a, b)
        print(f"  生成长度 {n:3d}: 一致 = {same}")
        if not same:
            print("    naive :", a.tolist())
            print("    cached:", b.tolist())
            raise SystemExit("❌ 差分测试失败：KV Cache 实现有 bug")

    print("\n" + "=" * 60)
    print("② 性能对比：生成同样多 token 的耗时")
    print("=" * 60)
    print(f"{'生成长度':>8} | {'naive (ms)':>11} | {'cached (ms)':>12} | {'加速比':>8}")
    print("-" * 50)
    for n in [16, 32, 64, 128]:
        t0 = time.perf_counter(); model.generate_naive(prompt, n); t1 = time.perf_counter()
        t2 = time.perf_counter(); model.generate_cached(prompt, n); t3 = time.perf_counter()
        tn, tc = (t1 - t0) * 1000, (t3 - t2) * 1000
        print(f"{n:>8} | {tn:>11.1f} | {tc:>12.1f} | {tn/tc:>7.2f}x")

    print("\n提示：模型很小，Python 开销占比大，所以加速比不会像论文里那么夸张。")
    print("     把 n_layers 或 d_model 调大，差距会更明显。")
