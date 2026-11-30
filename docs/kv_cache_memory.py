"""KV Cache 显存手算的验证脚本。

对照 docs/kv_cache_memory.md，验证：
1. 公式计算的结果是否正确
2. 理论值与 PyTorch 实际张量占用是否一致
3. H100 上的并发容量估算
"""

import torch

GiB = 1024 ** 3
MiB = 1024 ** 2
KiB = 1024


def kv_cache_bytes(L, n_kv, d_head, T, B=1, b=2):
    """KV Cache 字节数公式。"""
    return 2 * L * n_kv * d_head * T * B * b


def human(n):
    """字节数转易读单位。"""
    if n >= GiB:
        return f"{n / GiB:,.4g} GiB"
    if n >= MiB:
        return f"{n / MiB:,.4g} MiB"
    if n >= KiB:
        return f"{n / KiB:,.4g} KiB"
    return f"{n:,} B"


def check(name, actual, expected, tol=1.0):
    ok = abs(actual - expected) <= tol
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
    print(f"         计算值: {actual:,} B ({human(actual)})")
    print(f"         文档值: {expected:,} B ({human(expected)})")
    if not ok:
        print(f"         ⚠️ 差 {actual - expected:,} B")
    return ok


print("=" * 72)
print("一、五个模型的手算验证")
print("=" * 72)

results = []

# 1) nanoGPT
n = kv_cache_bytes(L=3, n_kv=4, d_head=24, T=128, B=1, b=4)
print("\n[1] nanoGPT  (L=3, n_kv=4, d_head=24, T=128, B=1, fp32)")
results.append(check("nanoGPT", n, 294_912))
print(f"         = {n / KiB} KiB")

# 2) Llama-2-7B MHA
n = kv_cache_bytes(L=32, n_kv=32, d_head=128, T=4096, B=1, b=2)
print("\n[2] Llama-2-7B MHA  (L=32, n_kv=32, d_head=128, T=4096, B=1, fp16)")
results.append(check("Llama-2-7B MHA", n, 2_147_483_648))
print(f"         = {n / GiB} GiB")

# 3) Llama-2-7B 假设 GQA
n = kv_cache_bytes(L=32, n_kv=8, d_head=128, T=4096, B=1, b=2)
print("\n[3] Llama-2-7B 假设 GQA  (n_kv=8)")
results.append(check("Llama-2-7B GQA", n, 536_870_912))
print(f"         = {n / MiB} MiB")

# 4) Llama-3-8B
n = kv_cache_bytes(L=32, n_kv=8, d_head=128, T=8192, B=1, b=2)
print("\n[4] Llama-3-8B  (L=32, n_kv=8, d_head=128, T=8192, B=1, fp16)")
results.append(check("Llama-3-8B", n, 1_073_741_824))
print(f"         = {n / GiB} GiB")

# 5) Llama-3-70B
n = kv_cache_bytes(L=80, n_kv=8, d_head=128, T=8192, B=1, b=2)
print("\n[5] Llama-3-70B  (L=80, n_kv=8, d_head=128, T=8192, B=1, fp16)")
results.append(check("Llama-3-70B", n, 2_684_354_560))
print(f"         = {n / GiB} GiB")


print("\n" + "=" * 72)
print("二、Llama-3-8B 不同长度的 cache")
print("=" * 72)
print(f"{'T':>8} | {'字节数':>16} | {'易读':>12}")
print("-" * 44)
for T in [128, 512, 2048, 8192, 32768]:
    n = kv_cache_bytes(L=32, n_kv=8, d_head=128, T=T, B=1, b=2)
    print(f"{T:>8} | {n:>16,} | {human(n):>12}")


print("\n" + "=" * 72)
print("三、Llama-3-8B 不同 batch 的 cache（T=8192）")
print("=" * 72)
print(f"{'B':>8} | {'字节数':>16} | {'易读':>12}")
print("-" * 44)
for B in [1, 8, 32, 64]:
    n = kv_cache_bytes(L=32, n_kv=8, d_head=128, T=8192, B=B, b=2)
    print(f"{B:>8} | {n:>16,} | {human(n):>12}")


print("\n" + "=" * 72)
print("四、理论公式 vs PyTorch 实际张量占用")
print("=" * 72)

cases = [
    ("nanoGPT",      3,  4,  24,  128, 1, torch.float32),
    ("Llama-3-8B",  32,  8, 128,  512, 1, torch.float16),
    ("Llama-3-8B",  32,  8, 128, 1024, 2, torch.float16),
]

for name, L, n_kv, d_head, T, B, dtype in cases:
    total_actual = 0
    for _ in range(L):
        k = torch.empty(B, n_kv, T, d_head, dtype=dtype)
        v = torch.empty(B, n_kv, T, d_head, dtype=dtype)
        total_actual += k.numel() * k.element_size() + v.numel() * v.element_size()
        del k, v
    theory = kv_cache_bytes(L, n_kv, d_head, T, B, b=torch.tensor([], dtype=dtype).element_size())
    ok = total_actual == theory
    print(f"\n  {name} (L={L}, n_kv={n_kv}, T={T}, B={B}, {str(dtype).split('.')[-1]})")
    print(f"    公式: {theory:,} B ({human(theory)})")
    print(f"    实际: {total_actual:,} B ({human(total_actual)})")
    print(f"    {'✅ 一致' if ok else '❌ 不一致'}")
    results.append(ok)


print("\n" + "=" * 72)
print("五、H100 80GB 上的并发容量估算")
print("=" * 72)
print("  假设：可用显存 76 GiB（留 4 GiB 给激活/框架）\n")

H100_USABLE = 76 * GiB

models = [
    # name,            L,  n_kv, d_head, T,   params(B), num_gpus
    ("Llama-2-7B(MHA)", 32, 32, 128, 4096, 7,  1),
    ("Llama-3-8B(GQA)", 32,  8, 128, 8192, 8,  1),
    ("Llama-3-70B(GQA)", 80, 8, 128, 8192, 70, 4),
]

print(f"{'模型':<18} {'权重(GiB)':>10} {'cache/条':>11} {'可用于cache':>12} {'最大并发':>9}")
print("-" * 68)
for name, L, n_kv, d_head, T, params_b, gpus in models:
    weight_bytes = params_b * 1e9 * 2            # fp16
    total_vram = H100_USABLE * gpus
    free = total_vram - weight_bytes
    per_seq = kv_cache_bytes(L, n_kv, d_head, T, B=1, b=2)
    max_conc = int(free // per_seq)
    print(f"{name:<18} {weight_bytes/GiB:>10.2f} {human(per_seq):>11} "
          f"{human(free):>12} {max_conc:>9}")

print("\n  说明：这是理论上限。实际可用并发会因显存碎片、预分配浪费而显著降低。")
print("        PagedAttention 的作用就是把实际值拉回接近理论上限。")


print("\n" + "=" * 72)
print("六、量化对 cache 的影响（Llama-3-8B, T=32768）")
print("=" * 72)
print(f"{'dtype':<10} {'b':>4} {'字节数':>16} {'易读':>10}")
print("-" * 44)
for dt_name, b in [("fp32", 4), ("fp16", 2), ("int8", 1), ("int4", 0.5)]:
    n = kv_cache_bytes(L=32, n_kv=8, d_head=128, T=32768, B=1, b=b)
    print(f"{dt_name:<10} {b:>4} {int(n):>16,} {human(int(n)):>10}")


print("\n" + "=" * 72)
print("七、快速估算技巧验证：每 1K token ≈ 4 × L (MiB)")
print("=" * 72)
print("  前提：d_head=128, n_kv=8, fp16\n")
for name, L in [("Llama-3-8B", 32), ("Llama-3-70B", 80)]:
    per_1k = kv_cache_bytes(L, 8, 128, 1024, B=1, b=2)
    rule = 4 * L
    print(f"  {name}: 精确值 = {per_1k/MiB:.2f} MiB/1K,  口诀 4×L = {rule} MiB  "
          f"{'✅' if abs(per_1k/MiB - rule) < 0.01 else '≈'}")


print("\n" + "=" * 72)
failed = results.count(False)
print(f"验证结果：共 {len(results)} 项，通过 {len(results) - failed}，失败 {failed}")
print("=" * 72)
