import math
import torch
import torch.nn.functional as F


class LayerNorm:
    """层归一化：沿【最后一维】（每个 token 自己的 d_model 维）归一化。

    注意：这和 BatchNorm 不同，LN 不看 batch，也不看 seq_len，
    只对每个 token 内部的 d_model 个数字做标准化。
    """

    def __init__(self, d_model, eps=1e-5):
        self.gamma = torch.ones(d_model)    # 可学习的缩放
        self.beta = torch.zeros(d_model)    # 可学习的偏移
        self.eps = eps

    def __call__(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        xhat = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * xhat + self.beta


class MultiHeadAttention:
    """多头自注意力（带 causal mask，decoder 用）。"""

    def __init__(self, d_model, heads):
        assert d_model % heads == 0, "d_model 必须能被 heads 整除"
        self.d_model = d_model
        self.heads = heads
        self.d_k = d_model // heads

        s = (1.0 / d_model) ** 0.5          # 小初始化，避免 softmax 饱和
        self.W_q = torch.randn(d_model, d_model) * s
        self.W_k = torch.randn(d_model, d_model) * s
        self.W_v = torch.randn(d_model, d_model) * s
        self.W_o = torch.randn(d_model, d_model) * s

    def __call__(self, x):
        B, T, _ = x.shape
        H, dk = self.heads, self.d_k

        # 投影后切分：(B, T, d_model) -> (B, H, T, dk)
        Q = (x @ self.W_q).view(B, T, H, dk).transpose(1, 2)
        K = (x @ self.W_k).view(B, T, H, dk).transpose(1, 2)
        V = (x @ self.W_v).view(B, T, H, dk).transpose(1, 2)

        # 缩放点积注意力
        scores = Q @ K.transpose(-2, -1) / (dk ** 0.5)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)

        # 加权求和后拼回 (B, T, d_model)
        out = attn @ V                                   # (B, H, T, dk)
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return out @ self.W_o


class FeedForward:
    """位置前馈网络：每个 token 独立过一个小 MLP，token 之间不交流。"""

    def __init__(self, d_model, mult=4):
        hidden = d_model * mult
        s = (1.0 / d_model) ** 0.5
        self.W1 = torch.randn(d_model, hidden) * s
        self.b1 = torch.zeros(hidden)
        self.W2 = torch.randn(hidden, d_model) * s
        self.b2 = torch.zeros(d_model)

    def __call__(self, x):
        h = F.gelu(x @ self.W1 + self.b1)
        return h @ self.W2 + self.b2


class Block:
    """Pre-LN 结构的 Transformer Block（现代模型都这么写）。"""

    def __init__(self, d_model, heads):
        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, heads)
        self.ln2 = LayerNorm(d_model)
        self.ffn = FeedForward(d_model)

    def __call__(self, x):
        x = x + self.attn(self.ln1(x))    # 注意力 + 残差
        x = x + self.ffn(self.ln2(x))     # FFN + 残差
        return x


def positional_encoding(T, d_model):
    """正弦/余弦绝对位置编码，返回 (T, d_model)。"""
    pe = torch.zeros(T, d_model)
    pos = torch.arange(T).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe
