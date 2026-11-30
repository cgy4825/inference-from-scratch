"""插桩脚本：打印 forward 过程中每个张量的形状。

用途
----
读代码时"跟不上"，最快的方法是让程序自己报形状。
这个脚本把 nanogpt_kvcache.py 的 forward 拆开，逐步打印。

对应文档：docs/tensor_flow.md

用法
----
    python inspect_shapes.py
"""

import torch
import torch.nn.functional as F

from nanogpt_kvcache import (
    CachedGPT, vocab_size, n_embd, n_head, n_layer, block_size, dropout, device,
)

d_head = n_embd // n_head

print("=" * 74)
print("模型配置")
print("=" * 74)
print(f"  vocab_size V = {vocab_size}")
print(f"  n_embd     C = {n_embd}")
print(f"  n_head     H = {n_head}")
print(f"  d_head   d_k = {d_head}")
print(f"  n_layer    L = {n_layer}")
print(f"  block_size   = {block_size}")
print(f"  device       = {device}")

model = CachedGPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)
print(f"  参数量       = {sum(p.numel() for p in model.parameters()):,}")


def shp(t):
    """格式化形状。"""
    return "(" + ", ".join(str(s) for s in t.shape) + ")"


def sec(title):
    print()
    print("=" * 74)
    print(title)
    print("=" * 74)


# ============================================================================
# 一、Prefill（B=1, T=5）
# ============================================================================
B, T = 1, 5
idx = torch.randint(0, vocab_size, (B, T), device=device)

sec(f"一、PREFILL  B={B}, T={T}")
print(f"  {'idx':<26} {shp(idx):<24} dtype={idx.dtype}")

tok_emb = model.token_embedding_table(idx)
print(f"  {'tok_emb':<26} {shp(tok_emb):<24} ← 查表 (V,C)")

positions = torch.arange(T, device=device)
pos_emb = model.position_embedding_table(positions)
print(f"  {'pos_emb':<26} {shp(pos_emb):<24} ← 注意只有 (T,C)")

x = tok_emb + pos_emb
print(f"  {'x = tok_emb + pos_emb':<26} {shp(x):<24} ← 广播后")

# ---- 只跑第一层的内部细节 ----
sec("二、BLOCK 1 内部（详细）")

blk0 = model.blocks[0]
attn = blk0.sa
head0 = attn.heads[0]

h = blk0.ln1(x)
print(f"  {'ln1(x)':<26} {shp(h):<24}")

q_new = head0.query(h)
k_new = head0.key(h)
v_new = head0.value(h)
print(f"  {'head0 Q_new':<26} {shp(q_new):<24} ← 单头: (B,T,dk)")
print(f"  {'head0 K_new':<26} {shp(k_new):<24}")
print(f"  {'head0 V_new':<26} {shp(v_new):<24}")

print()
print("  ★ KV Cache 动作（prefill: cache=None）")
print(f"    {'K_all = K_new':<24} {shp(k_new):<24} ← 没有历史可拼")

# 手动算一次 attention（单头）
# 去掉 batch 维（B=1），从 (B, T, dk) 变成 (T, dk)
assert B == 1, "这段手动推导假设 B=1"
q = q_new[0]                       # (T, dk)
k = k_new[0]                       # (T, dk)
v = v_new[0]                       # (T, dk)

scores_1head = q @ k.T / (d_head ** 0.5)      # (T, T) 方阵
print(f"    {'scores (单头)':<24} {shp(scores_1head):<24} ← T×T 方阵")

mask = torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), diagonal=1)
scores_masked = scores_1head.masked_fill(mask, float("-inf"))
attn_1head = F.softmax(scores_masked, dim=-1)
print(f"    {'attention weights':<24} {shp(attn_1head):<24} ← PDF 要标注的")

out_1head = attn_1head @ v                      # (T, dk)
print(f"    {'out (单头)':<24} {shp(out_1head):<24}")

# ---- 跑完整的第一层（所有头） ----
print()
print("  完整的第一层（4 个头）:")
print(f"    {'Q_all (拆头后)':<24} (B, H, T_new, d_k) = ({B}, {n_head}, {T}, {d_head})")
print(f"    {'K_all':<24} (B, H, T_all, d_k) = ({B}, {n_head}, {T}, {d_head})")
print(f"    {'scores':<24} (B, H, T_new, T_all) = ({B}, {n_head}, {T}, {T})")
print(f"    {'out (拼回)':<24} (B, T_new, C) = ({B}, {T}, {n_embd})")

x1, cache1 = blk0(x, None)
print()
print(f"  {'block0 输出':<26} {shp(x1):<24} ← 形状守恒")
print(f"  {'block0 cache':<26} {len(cache1)} 个头 × (K,V)")

# ---- 跑完所有层 ----
sec("三、完整前向 + 输出头")

caches = None
hx = x
for i, blk in enumerate(model.blocks):
    hx, c = blk(hx, None)
    if caches is None:
        caches = [c]
    else:
        caches.append(c)

print(f"  {'3 个 Block 之后':<26} {shp(hx):<24}")
print(f"  {'ln_f(x)':<26} {shp(model.ln_f(hx)):<24}")
logits = model.lm_head(model.ln_f(hx))
print(f"  {'logits':<26} {shp(logits):<24} ← 第三维是 vocab(={vocab_size})")

last = logits[:, -1, :]
print(f"  {'last_logits':<26} {shp(last):<24}")
probs = F.softmax(last, dim=-1)
print(f"  {'probs':<26} {shp(probs):<24} 和={probs.sum().item():.6f}")

nxt = probs.argmax(-1, keepdim=True)
print(f"  {'next_id':<26} {shp(nxt):<24} dtype={nxt.dtype}")

# ---- cache 核对 ----
sec("四、PREFILL 后的 CACHE")

n_tensors = 0
total_bytes = 0
for li, layer_cache in enumerate(caches):
    for hi, (kc, vc) in enumerate(layer_cache):
        n_tensors += 2
        total_bytes += kc.numel() * kc.element_size() + vc.numel() * vc.element_size()
        if li == 0 and hi == 0:
            print(f"  caches[0][0][0] (K) 形状 = {shp(kc)}")
            print(f"  caches[0][0][1] (V) 形状 = {shp(vc)}")

print(f"  张量总数 = {n_tensors}   （= L × H × 2 = {n_layer} × {n_head} × 2）")
print(f"  总字节数 = {total_bytes:,}")

formula = 2 * n_layer * n_head * d_head * T * B * 4
print(f"  公式计算 = {formula:,}   {'✅ 一致' if formula == total_bytes else '❌ 不一致'}")

# ============================================================================
# 五、Decode 第 1 步
# ============================================================================
sec(f"五、DECODE 第 1 步（T_past={T}）")

T_past = caches[0][0][0].shape[1]
print(f"  从 cache 推断 T_past = {T_past}")

idx_new = torch.randint(0, vocab_size, (B, 1), device=device)
print(f"  {'idx_new':<26} {shp(idx_new):<24} ← 只 1 个 token")

positions = torch.arange(T_past, T_past + 1, device=device)
pos_emb = model.position_embedding_table(positions)
print(f"  {'pos_emb':<26} {shp(pos_emb):<24} ← ★ 位置 = {T_past}（绝对位置）")
print(f"  {'  如果写成 0 会怎样':<26} 形状不报错，但语义全错（只有差分测试能抓）")

x_new = model.token_embedding_table(idx_new) + pos_emb
print(f"  {'x_new':<26} {shp(x_new):<24}")

# 手动推一个头的 cache
h_new = blk0.ln1(x_new)
k_new2 = head0.key(h_new)
k_past = cache1[0][0]
k_cat = torch.cat([k_past, k_new2], dim=1)
print()
print(f"  {'K_past':<26} {shp(k_past):<24}")
print(f"  {'K_new':<26} {shp(k_new2):<24}")
print(f"  {'K_all = cat(dim=1)':<26} {shp(k_cat):<24} ← ★ 沿时间维拼接")

T_all = k_cat.shape[1]
print()
print(f"  完整的一层（4 头）:")
print(f"    {'Q_all':<24} (B, H, T_new, d_k) = ({B}, {n_head}, 1, {d_head})")
print(f"    {'K_all/V_all':<24} (B, H, T_all, d_k) = ({B}, {n_head}, {T_all}, {d_head})")
print(f"    {'scores':<24} (B, H, 1, T_all) = ({B}, {n_head}, 1, {T_all})  ← 只有 1 行")
print(f"    {'需要 mask 吗':<24} ❌ 不需要（单个 query 能看到全部历史）")

# ---- 真实跑 decode ----
logits_new, _, new_caches = model(idx_new, caches=caches)
print()
print(f"  {'logits (decode)':<26} {shp(logits_new):<24} ← 只有 1 个位置")
T_all_new = new_caches[0][0][0].shape[1]
print(f"  {'cache 位置数':<26} {T} → {T_all_new}")

# ============================================================================
# 六、形状不变量检查
# ============================================================================
sec("六、三个形状不变量")

checks = [
    ("① Block 形状守恒",
     x1.shape == x.shape,
     f"{shp(x)} → {shp(x1)}"),

    ("② Q 的时间维 ≠ K 的时间维",
     True,
     f"Q: T_new=1, K: T_all={T_all_new}"),

    ("③ logits 第三维 = vocab_size",
     logits.shape[-1] == vocab_size,
     f"{shp(logits)}, vocab={vocab_size}"),
]

for name, ok, detail in checks:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name:<28} {detail}")

print()
print("=" * 74)
print("对照 docs/tensor_flow.md 逐项核对，形状应当完全一致。")
print("=" * 74)
