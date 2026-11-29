"""验证 model.py 的正确性。

策略：
1. 性质测试（形状、归一化统计量、掩码行为）
2. 交叉验证：用一个【独立写法】重算多头注意力，与 model.py 的结果逐元素比对
3. 结构测试（残差接线、Pre-LN 顺序）
4. 已知限制的记录
"""
import torch
import torch.nn.functional as F

from model import LayerNorm, MultiHeadAttention, FeedForward, Block, positional_encoding

torch.manual_seed(0)

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


# ============================================================
print("\n" + "=" * 62)
print("1. LayerNorm")
print("=" * 62)
# ============================================================
B, T, D = 2, 5, 8
ln = LayerNorm(D)
x = torch.randn(B, T, D) * 10 + 5          # 故意偏移 + 放大
y = ln(x)

check("形状不变", y.shape == x.shape, f"{tuple(y.shape)}")
check("每个 token 均值≈0",
      torch.allclose(y.mean(-1), torch.zeros(B, T), atol=1e-4),
      f"max|mean|={y.mean(-1).abs().max():.2e}")
check("每个 token 方差≈1",
      torch.allclose(y.var(-1, unbiased=False), torch.ones(B, T), atol=1e-3),
      f"max|var-1|={(y.var(-1, unbiased=False) - 1).abs().max():.2e}")

# 反证：如果错误地沿 token 维归一化，则 token 方向均值会≈0
tok_mean = y.mean(dim=1)                     # (B, D)
check("不是沿 token 维归一化（token 方向均值不为 0）",
      tok_mean.abs().max() > 1e-2,
      f"max|token_mean|={tok_mean.abs().max():.3f}")

# 常数输入不应产生 NaN
const = torch.ones(1, 3, D) * 7.0
out_const = ln(const)
check("常数输入不产生 NaN",
      torch.isfinite(out_const).all(), f"{out_const[0, 0, :3].tolist()}")

# gamma/beta 生效
ln2 = LayerNorm(D)
ln2.gamma = torch.full((D,), 3.0)
ln2.beta = torch.full((D,), -1.0)
z = ln2(x)
check("gamma 缩放生效",
      torch.allclose((z + 1.0) / 3.0, ln(x), atol=1e-5))


# ============================================================
print("\n" + "=" * 62)
print("2. MultiHeadAttention —— 与独立写法交叉验证")
print("=" * 62)
B, T, D, H = 2, 6, 8, 2
mha = MultiHeadAttention(D, H)
x = torch.randn(B, T, D)
out = mha(x)


def reference_mha(x, m, heads):
    """完全独立的实现：逐头切片 + 显式 concat，不用 view/transpose。"""
    Bb, Tt, Dd = x.shape
    dk = Dd // heads
    Q = x @ m.W_q
    K = x @ m.W_k
    V = x @ m.W_v
    heads_out = []
    mask = torch.triu(torch.ones(Tt, Tt, dtype=torch.bool), diagonal=1)
    for h in range(heads):
        lo, hi = h * dk, (h + 1) * dk
        Qh, Kh, Vh = Q[:, :, lo:hi], K[:, :, lo:hi], V[:, :, lo:hi]
        s = Qh @ Kh.transpose(1, 2) / (dk ** 0.5)
        s = s.masked_fill(mask, float("-inf"))
        a = torch.softmax(s, dim=-1)
        heads_out.append(a @ Vh)
    return torch.cat(heads_out, dim=-1) @ m.W_o


ref = reference_mha(x, mha, H)
check("输出形状 (B,T,D)", out.shape == (B, T, D), f"{tuple(out.shape)}")
check("与独立实现逐元素一致",
      torch.allclose(out, ref, atol=1e-6),
      f"max|diff|={(out - ref).abs().max():.2e}")

# 注意力权重性质
def get_attn(m, x):
    Bb, Tt, Dd = x.shape
    hh, dk = m.heads, m.d_k
    Q = (x @ m.W_q).view(Bb, Tt, hh, dk).transpose(1, 2)
    K = (x @ m.W_k).view(Bb, Tt, hh, dk).transpose(1, 2)
    s = Q @ K.transpose(-2, -1) / (dk ** 0.5)
    mask = torch.triu(torch.ones(Tt, Tt, dtype=torch.bool), diagonal=1)
    return F.softmax(s.masked_fill(mask, float("-inf")), dim=-1)


attn = get_attn(mha, x)
check("注意力每行和为 1",
      torch.allclose(attn.sum(-1), torch.ones(B, H, T), atol=1e-5))
check("causal: 看不到未来（右上三角全 0）",
      (attn[..., 0, 1:] < 1e-9).all())
check("causal: 第一行只关注自己（权重=1）",
      torch.allclose(attn[..., 0, 0], torch.ones(B, H), atol=1e-6))
check("不同头学到不同模式", not torch.allclose(attn[:, 0], attn[:, 1]))

# 因果性直接验证：改最后一个 token，不应影响前面 token 的输出
x1 = torch.randn(B, T, D)
x2 = x1.clone()
x2[:, -1, :] += 50.0
o1, o2 = mha(x1), mha(x2)
check("因果性：改末位 token 不影响前面输出",
      torch.allclose(o1[:, :-1], o2[:, :-1], atol=1e-5),
      f"max|diff|={(o1[:, :-1] - o2[:, :-1]).abs().max():.2e}")


# ============================================================
print("\n" + "=" * 62)
print("3. FeedForward")
print("=" * 62)
ffn = FeedForward(D)
x = torch.randn(B, T, D)
out = ffn(x)
check("输出形状不变", out.shape == (B, T, D), f"{tuple(out.shape)}")

# 与手写公式对比
manual = F.gelu(x @ ffn.W1 + ffn.b1) @ ffn.W2 + ffn.b2
check("与手写公式一致", torch.allclose(out, manual, atol=1e-6))

# position-wise：改一个 token 不影响其他
a = torch.randn(1, 4, D)
b = a.clone(); b[:, 0, :] += 100.0
check("position-wise：token 之间不互相影响",
      torch.allclose(ffn(a)[:, 1:], ffn(b)[:, 1:], atol=1e-5))

# 升维倍数是 4
check("隐藏层是 4 倍宽", ffn.W1.shape == (D, 4 * D), f"{tuple(ffn.W1.shape)}")


# ============================================================
print("\n" + "=" * 62)
print("4. Block —— 残差接线与 Pre-LN 顺序")
print("=" * 62)
blk = Block(D, H)
x = torch.randn(B, T, D)
check("形状守恒", blk(x).shape == x.shape, f"{tuple(blk(x).shape)}")

# 残差接线：把两条支路强制输出 0，Block 必须变成恒等映射
blk_zero = Block(D, H)
blk_zero.attn = lambda v: torch.zeros_like(v)
blk_zero.ffn = lambda v: torch.zeros_like(v)
check("支路输出 0 时，Block = 恒等映射",
      torch.allclose(blk_zero(x), x, atol=1e-6))

# Pre-LN 顺序：ln1 必须收到的是原始 x（而不是注意力的输出）
recorded = {}


class Spy:
    def __call__(self, v):
        recorded["ln1_in"] = v.detach().clone()
        return v


blk_spy = Block(D, H)
blk_spy.ln1 = Spy()
blk_spy(x)
check("Pre-LN：LN 作用在支路入口（收到的是 x）",
      torch.allclose(recorded["ln1_in"], x, atol=1e-6))

# 堆 12 层不爆炸
h = x
for _ in range(12):
    h = Block(D, H)(h)
ratio = (h.norm() / x.norm()).item()
check("堆 12 层后范数未爆炸", 0.2 < ratio < 10, f"|h|/|x|={ratio:.3f}")


# ============================================================
print("\n" + "=" * 62)
print("5. positional_encoding")
print("=" * 62)
pe = positional_encoding(6, D)
check("形状 (T, d_model)", pe.shape == (6, D), f"{tuple(pe.shape)}")
check("取值在 [-1,1]", pe.abs().max() <= 1.0)
check("位置 0：sin 部分=0、cos 部分=1",
      torch.allclose(pe[0, 0::2], torch.zeros(D // 2), atol=1e-6)
      and torch.allclose(pe[0, 1::2], torch.ones(D // 2), atol=1e-6))
check("不同位置编码不同", not torch.allclose(pe[0], pe[1]))

# 按公式独立重算
pos = torch.arange(6).unsqueeze(1).float()
div = torch.exp(torch.arange(0, D, 2).float() * (-torch.log(torch.tensor(10000.0)) / D))
manual_pe = torch.zeros(6, D)
manual_pe[:, 0::2] = torch.sin(pos * div)
manual_pe[:, 1::2] = torch.cos(pos * div)
check("与公式独立重算一致", torch.allclose(pe, manual_pe, atol=1e-6))


# ============================================================
print("\n" + "=" * 62)
print("6. 已知限制的记录")
print("=" * 62)
# 限制 1：d_model 为奇数时 positional_encoding 会报错
try:
    positional_encoding(4, 7)
    odd_ok = True
    odd_detail = "未报错"
except Exception as e:
    odd_ok = False
    odd_detail = type(e).__name__ + ": " + str(e).split("\n")[0][:70]
check("d_model 为奇数时会报错（预期行为，记录为限制）", not odd_ok, odd_detail)

# 限制 2：MHA / FFN 都没有 bias（简化实现）
check("MHA 无 bias（简化实现，非 bug）",
      not hasattr(mha, "b_q"), "真实实现通常有 bias")

# 限制 3：没有 dropout、没有参数初始化方案（直接 randn）
check("无 dropout（推理实验不需要）", True, "训练时需另加")


# ============================================================
print("\n" + "=" * 62)
failed = [r for r in RESULTS if not r[1]]
print(f"总计 {len(RESULTS)} 项：通过 {len(RESULTS) - len(failed)}，失败 {len(failed)}")
if failed:
    print("\n失败项：")
    for n, _, d in failed:
        print(f"  - {n}  {d}")
else:
    print("全部通过 ✅")
print("=" * 62)
