"""mini GPT：字符级语言模型，用来验证推理流程并为 KV Cache 优化做准备。

这一版【没有】KV Cache：每次生成新 token 都要把整个序列重算一遍。
这正是下一步要优化的地方。
"""
import time
import torch
import torch.nn.functional as F

from model import Block, LayerNorm, positional_encoding


# ---------- 1. 一个极小的字符级词表 ----------
TEXT = (
    "hello world, this is a tiny language model built from scratch "
    "for kv cache experiments. we want to measure how much time is "
    "wasted by recomputing the whole prefix at every step. "
)
CHARS = sorted(set(TEXT))
VOCAB_SIZE = len(CHARS)
stoi = {c: i for i, c in enumerate(CHARS)}
itos = {i: c for c, i in stoi.items()}


def encode(s):
    return torch.tensor([[stoi[c] for c in s]], dtype=torch.long)


def decode(ids):
    return "".join(itos[int(i)] for i in ids)


# ---------- 2. 模型 ----------
class GPT:
    def __init__(self, vocab_size, d_model, heads, n_layers, max_T):
        self.vocab_size = vocab_size
        self.max_T = max_T

        self.tok_emb = torch.randn(vocab_size, d_model) * 0.02
        self.pos_emb = positional_encoding(max_T, d_model)      # (max_T, d_model)

        self.blocks = [Block(d_model, heads) for _ in range(n_layers)]
        self.ln_f = LayerNorm(d_model)
        self.lm_head = torch.randn(d_model, vocab_size) * 0.02

    def forward(self, idx):
        """idx: (B, T) 的 long 张量，返回 logits (B, T, vocab_size)。"""
        B, T = idx.shape
        assert T <= self.max_T

        x = self.tok_emb[idx] + self.pos_emb[:T].unsqueeze(0)    # (B, T, d_model)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return x @ self.lm_head                                  # (B, T, vocab_size)

    @torch.no_grad()
    def generate(self, idx, n_new, temperature=1.0):
        """最朴素的生成：每步都把整个序列重算一遍。"""
        for _ in range(n_new):
            logits = self.forward(idx)          # ← 每步重算【全部】前缀
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)    # (B, 1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


# ---------- 3. 跑起来 ----------
if __name__ == "__main__":
    torch.manual_seed(0)

    config = dict(vocab_size=VOCAB_SIZE, d_model=64, heads=4, n_layers=4, max_T=256)
    print("配置:", config)

    model = GPT(**config)

    prompt = "hello"
    idx = encode(prompt)
    print(f"\n提示词: {prompt!r}  -> ids {idx.tolist()}")

    # 前向一次，检查形状
    logits = model.forward(idx)
    print(f"logits 形状: {tuple(logits.shape)}   (B, T, vocab)  T={idx.shape[1]}")
    print(f"词表大小: {VOCAB_SIZE}")

    # 生成
    for n_new in [20, 50, 100]:
        t0 = time.perf_counter()
        out = model.generate(idx, n_new)
        dt = time.perf_counter() - t0
        print(f"\n生成 {n_new:3d} 个 token: {dt*1000:7.1f} ms")
        print(f"  {decode(out[0])}")

    print("\n注意：权重是随机初始化的，所以输出是乱码。")
    print("我们关心的不是文字质量，而是【生成耗时如何随长度增长】。")
