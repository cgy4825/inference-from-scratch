"""演示：差分测试如何抓住「形状全对、数值全错」的 bug。

实验设计
--------
1. 基线：正确的 KV Cache 实现 → 差分测试应当通过（差异 ~1e-7）
2. 注入 bug A：位置编码写死成 0（decode 时用位置 0）
3. 注入 bug B：prefill 时忘记加 causal mask

每一步都先打印「形状检查结果」，再打印「差分测试结果」，
用来说明：形状检查抓不到，差分测试能抓到。
"""

import pathlib
import sys

import torch
import torch.nn.functional as F

# 把仓库根目录加进 sys.path，这样才能 import 上级目录的 nanogpt_kvcache
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from nanogpt_kvcache import (
    CachedGPT, vocab_size, n_embd, n_head, n_layer, block_size, dropout, device,
)

torch.manual_seed(0)
model = CachedGPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout).to(device)

prompt = torch.randint(0, vocab_size, (1, 5), device=device)
N_STEPS = 15


def diff_test(m, prompt, n_steps=N_STEPS):
    """返回 (最大 logits 差异, token 是否全程一致, 是否形状正常)。"""
    idx = prompt.clone()
    caches = None
    max_diff = 0.0
    tokens_ok = True
    shapes_ok = True

    for step in range(n_steps):
        logits_naive, _, _ = m(idx)
        last_naive = logits_naive[:, -1, :]

        if step == 0:
            logits_cached, _, caches = m(idx, caches=None)
        else:
            logits_cached, _, caches = m(idx[:, -1:], caches=caches)
        last_cached = logits_cached[:, -1, :]

        # 形状检查
        if last_naive.shape != last_cached.shape:
            shapes_ok = False
            break

        diff = (last_naive - last_cached).abs().max().item()
        max_diff = max(max_diff, diff)

        n1 = last_naive.argmax(-1, keepdim=True)
        n2 = last_cached.argmax(-1, keepdim=True)
        if not torch.equal(n1, n2):
            tokens_ok = False

        idx = torch.cat([idx, n1], dim=1)

    return max_diff, tokens_ok, shapes_ok


def report(title, max_diff, tokens_ok, shapes_ok):
    print(f"\n  {title}")
    print(f"    形状检查        : {'✅ 通过' if shapes_ok else '❌ 失败'}")
    print(f"    logits 最大差异 : {max_diff:.6f}")
    print(f"    选出的 token 一致: {'✅ 是' if tokens_ok else '❌ 否'}")
    verdict = "✅ 通过（认为实现正确）" if (shapes_ok and tokens_ok and max_diff < 1e-4) \
              else "❌ 失败（抓到了 bug）"
    print(f"    差分测试结论    : {verdict}")


# ============================================================================
# 实验 1：基线（正确实现）
# ============================================================================
print("=" * 76)
print("实验 1：正确实现（基线）")
print("=" * 76)

original_forward = CachedGPT.forward
r = diff_test(model, prompt)
report("[正确实现]", *r)


# ============================================================================
# 实验 2：注入 bug A —— 位置编码写死成 0
# ============================================================================
print()
print("=" * 76)
print("实验 2：注入 bug A —— decode 时位置编码写成 0")
print("=" * 76)
print("  改动：pos_start 永远为 0（正确的应该是 caches[0][0][0].shape[1]）")


def buggy_forward_pos0(self, idx, targets=None, caches=None):
    """完全照抄正确实现，只把 pos_start 改成 0。"""
    B, T_new = idx.shape
    pos_start = 0                                     # ← 唯一的改动（BUG）

    tok_emb = self.token_embedding_table(idx)
    positions = torch.arange(pos_start, pos_start + T_new, device=idx.device)
    pos_emb = self.position_embedding_table(positions)
    x = tok_emb + pos_emb

    new_caches = []
    for blk, c in zip(self.blocks, caches if caches else [None] * len(self.blocks)):
        x, nc = blk(x, c)
        new_caches.append(nc)

    x = self.ln_f(x)
    logits = self.lm_head(x)

    loss = None
    if targets is not None:
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
    return logits, loss, new_caches


CachedGPT.forward = buggy_forward_pos0
r = diff_test(model, prompt)
report("[bug A: pos_start=0]", *r)
CachedGPT.forward = original_forward


# ============================================================================
# 实验 3：注入 bug B —— prefill 时忘记 causal mask
# ============================================================================
print()
print("=" * 76)
print("实验 3：注入 bug B —— prefill 时忘记加 causal mask")
print("=" * 76)
print("  改动：把 `if T_new > 1:` 改成 `if False:`（永远不加 mask）")

from nanogpt_kvcache import CachedHead

original_head_forward = CachedHead.forward


def buggy_head_forward(self, x, cache=None):
    """照抄正确实现，只是永远不加 mask。"""
    B, T_new, C = x.shape
    q = self.query(x)
    k_new = self.key(x)
    v_new = self.value(x)

    if cache is None:
        k, v = k_new, v_new
    else:
        k_past, v_past = cache
        k = torch.cat([k_past, k_new], dim=1)
        v = torch.cat([v_past, v_new], dim=1)

    wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)

    if False:                                          # ← 改动：永远不 mask
        T_past = k.shape[1] - T_new
        mask = torch.triu(
            torch.ones(T_new, k.shape[1], dtype=torch.bool, device=x.device),
            diagonal=1 + T_past,
        )
        wei = wei.masked_fill(mask, float("-inf"))

    wei = F.softmax(wei, dim=-1)
    out = wei @ v
    return out, (k, v)


CachedHead.forward = buggy_head_forward
r = diff_test(model, prompt)
report("[bug B: 无 causal mask]", *r)
CachedHead.forward = original_head_forward


# ============================================================================
# 对照：正常实现上，形状检查全部通过
# ============================================================================
print()
print("=" * 76)
print("对照总结")
print("=" * 76)
print("""
  两个 bug 的共同特征：
    ① 都不报错
    ② 形状全部正确
    ③ 代码看起来完全合理

  唯一能发现它们的手段：差分测试。

  这正是我在文档里反复强调"差分测试是唯一可靠验收标准"的原因。
""")
