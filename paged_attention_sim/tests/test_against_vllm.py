"""用真实 vLLM 的数据校验模拟器的块计算。

校验三件事
----------
1. **每 token 字节数**：报告一从启动日志反推出 28,677 B/token，
   与公式 2×L×n_kv×d_head×b = 28,672 是否一致（误差应 < 0.1%）

2. **并发上限公式**：vLLM 日志里 ``Maximum concurrency for 32,768 tokens
   per request: 25.97x``，是否等于 ``总 token 数 / max_model_len``

3. **模拟器自身的块计算**：在缩小规模的仿真里，峰值并发是否等于
   ``块池大小 / 每请求块数``（允许因请求数不足或调度开销略低）

数据来源
--------
- 报告一 §3.5.1：RTX 4080，Available KV cache memory 22.73 GiB，
  GPU KV cache size 851,072 tokens
- 报告六：RTX 4090，36.18 GiB，1,354,976 tokens
- Qwen2.5-1.5B：L=28, n_kv=2, d_head=128

用法::

    python -m paged_attention_sim.tests.test_against_vllm
"""

from __future__ import annotations

import sys

from ..sim.core import Engine, Request

# ---- 真机实测数据（报告一 / 报告六）----
VLLM_4080 = {"avail_gib": 22.73, "tokens": 851_072, "max_model_len": 32_768}
VLLM_4090 = {"avail_gib": 36.18, "tokens": 1_354_976, "max_model_len": 32_768}

# ---- Qwen2.5-1.5B 的架构参数 ----
NUM_LAYERS = 28
NUM_KV_HEADS = 2
HEAD_DIM = 128
BYTES_PER_ELEM = 2          # bf16
BLOCK_SIZE = 16             # 报告里推断的 vLLM 0.20 默认值


def bytes_per_token_formula() -> int:
    """KV Cache 每 token 字节数：2（K 和 V）× L × n_kv × d_head × 字节数。"""
    return 2 * NUM_LAYERS * NUM_KV_HEADS * HEAD_DIM * BYTES_PER_ELEM


def test_bytes_per_token() -> int:
    print("=" * 78)
    print("校验 1：每 token 字节数（反推 vs 公式）")
    print("=" * 78)
    expected = bytes_per_token_formula()
    bad = 0
    print(f"  公式：2 × {NUM_LAYERS} × {NUM_KV_HEADS} × {HEAD_DIM} × "
          f"{BYTES_PER_ELEM} = {expected:,} B/token\n")

    for label, d in [("RTX 4080", VLLM_4080), ("RTX 4090", VLLM_4090)]:
        avail_bytes = d["avail_gib"] * (1024 ** 3)
        derived = avail_bytes / d["tokens"]
        err = abs(derived - expected) / expected * 100
        ok = err < 0.1
        print(f"  {label}: {d['avail_gib']} GiB / {d['tokens']:,} token "
              f"= {derived:,.0f} B/token")
        print(f"           与公式差 {err:.3f}%  {'✅' if ok else '❌'}")
        if not ok:
            bad += 1
    return bad


def test_concurrency_formula() -> int:
    print("\n" + "=" * 78)
    print("校验 2：并发上限 = 总 token 数 / max_model_len")
    print("=" * 78)
    bad = 0
    for label, d in [("RTX 4080", VLLM_4080), ("RTX 4090", VLLM_4090)]:
        c = d["tokens"] / d["max_model_len"]
        print(f"  {label}: {d['tokens']:,} / {d['max_model_len']:,} = {c:.4f}x")

    # vLLM 日志里 4080 报的是 25.97x
    c4080 = VLLM_4080["tokens"] / VLLM_4080["max_model_len"]
    ok = abs(c4080 - 25.97) < 0.01
    print(f"\n  vLLM 日志里 4080 报的是 25.97x，"
          f"算出来 {c4080:.4f}x  {'✅' if ok else '❌'}")
    if not ok:
        bad += 1
    return bad


def test_block_bytes() -> int:
    print("\n" + "=" * 78)
    print("校验 3：一个物理块的字节数")
    print("=" * 78)
    per_token = bytes_per_token_formula()
    per_block = per_token * BLOCK_SIZE
    print(f"  每 token {per_token:,} B × 每块 {BLOCK_SIZE} token "
          f"= {per_block:,} B = {per_block / 1024:.0f} KiB")
    ok = per_block == 458_752
    print(f"  预期 458,752 B  {'✅' if ok else '❌'}")
    return 0 if ok else 1


def test_simulator_scaling() -> int:
    """缩小规模仿真：峰值并发应接近 块池 / 每请求块数。

    用真实比例的一个缩小版：
      每个请求 max_len = 1024 token = 64 块
      块池 = 256 块
      预期并发 = 256 / 64 = 4
    """
    print("\n" + "=" * 78)
    print("校验 4：模拟器自身的并发上限")
    print("=" * 78)

    n_blocks = 256
    # ⚠️ prompt_len 必须小于 max_len：若相等，请求被接纳的瞬间就"完成"，
    #    快照里永远看不到它 running（第一版测试就踩了这个坑）
    prompt_len = 1024
    max_len = 1040          # 只多 16 token，保证会进入 decode 阶段
    # ⚠️ 关键：vLLM 的 "Maximum concurrency for N tokens per request"
    #    用的是 max_model_len（请求最终会占满），不是 prompt 长度。
    #    第一版测试用 prompt 长度算，得到 4，实际只有 3——
    #    因为请求接纳后立刻要第 65 块，把预留的空间吃掉了。
    blocks_per_req = -(-max_len // BLOCK_SIZE)    # 向上取整 = 65
    expect = n_blocks // blocks_per_req

    eng = Engine(num_blocks=n_blocks, block_size=BLOCK_SIZE,
                 max_steps=200, enable_preemption=False, alloc_mode="paged")
    reqs = [Request(i, i, prompt_len=prompt_len, max_len=max_len,
                    target_len=max_len)
            for i in range(expect + 4)]   # 故意多给，压到上限
    snaps = eng.run(reqs)
    peak = max(len(s.running) for s in snaps)
    peak_alloc = max(s.allocated_blocks for s in snaps)

    print(f"  块池 {n_blocks} 块，每请求最终 {blocks_per_req} 块 "
          f"→ 预期并发 {n_blocks}/{blocks_per_req} = {expect}")
    print(f"  模拟峰值并发 {peak}，峰值已分配块 {peak_alloc}")
    ok = (peak == expect) and (peak_alloc <= n_blocks)
    print(f"  {'✅ 一致' if ok else '❌ 不一致'}")
    return 0 if ok else 1


def main() -> None:
    bad = 0
    bad += test_bytes_per_token()
    bad += test_concurrency_formula()
    bad += test_block_bytes()
    bad += test_simulator_scaling()

    print("\n" + "=" * 78)
    print(f"总计 {'✅ 全部一致' if bad == 0 else f'❌ {bad} 处不一致'}")
    print("=" * 78)
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
