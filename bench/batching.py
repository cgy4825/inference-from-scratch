#!/usr/bin/env python3
"""静态批处理 vs 连续批处理。

vLLM 的核心贡献之一是 iteration-level scheduling（又称 continuous
batching）：每一个 decode step 都重新组批，任何请求完成就立刻让新请求补位。

作为对照，本脚本模拟"静态批处理"：一次取 N 个请求组成一个 batch，
**这一批全部跑完**才开始下一批。

为什么输出长度必须不等
----------------------
如果所有请求输出长度相同，静态批处理也不会有浪费——
一批里所有请求同时完成。

只有当长度不一致时差异才显现：一批里有 16 token 和 128 token 的请求，
前者早早完成却占着槽位，GPU 无法利用这些空槽。

⚠️ 测量陷阱：必须让系统饱和
--------------------------
场景 B 的墙钟时间包含"请求陆续到达"的时间。如果到达速度慢于
处理速度，测出来的"吞吐"其实由**客户端发送速率**决定，而不是
服务端能力，会得出完全相反的结论。

实测（输出长度 16~128，32 个请求，并发 8）：

==================  =========  =========
到达间隔            B/A 吞吐   说明
==================  =========  =========
0.15 s              **0.53×**  未饱和（到达耗时 4.65 s）
0.05 s              **1.32×**  饱和
0.01 s              **1.48×**  接近同时到达
==================  =========  =========

→ 到达越快，B 的优势越大，并收敛到真实优势（估计 1.5–1.8×）。

用法
----
::

    # 未饱和（会得出"连续批处理更慢"的假象）
    python batching.py --n 32 --conc 8 --interval 0.15

    # 饱和（真实对比）
    python batching.py --n 32 --conc 8 --interval 0.05
    python batching.py --n 32 --conc 8 --interval 0.01
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time

import aiohttp

#: 输出长度的候选池——刻意拉开差距，放大静态批处理的浪费
OUTPUT_LENGTH_CHOICES = [16, 32, 64, 96, 128]


def percentile(values: list[float], p: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * p / 100.0
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


async def one_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> tuple[float, int]:
    """返回 (端到端延迟, 输出 token 数)。"""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }

    t0 = time.perf_counter()
    n_tok = 0
    async with session.post(url, json=payload) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            if not raw.startswith(b"data: "):
                continue
            chunk = raw[6:].strip()
            if chunk == b"[DONE]":
                break
            try:
                obj = json.loads(chunk)
            except json.JSONDecodeError:
                continue
            choices = obj.get("choices") or []
            if not choices:
                continue
            if (choices[0].get("delta") or {}).get("content"):
                n_tok += 1

    return time.perf_counter() - t0, n_tok


async def run_static(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    lengths: list[int],
    batch_size: int,
) -> tuple[list[float], int, float]:
    """静态批处理：一批全部完成才发下一批。"""
    latencies: list[float] = []
    total_tokens = 0
    t_start = time.perf_counter()

    for start in range(0, len(lengths), batch_size):
        group = lengths[start:start + batch_size]
        results = await asyncio.gather(*[
            one_request(session, url, model, prompt, n) for n in group
        ])
        latencies.extend(r[0] for r in results)
        total_tokens += sum(r[1] for r in results)

    return latencies, total_tokens, time.perf_counter() - t_start


async def run_continuous(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    lengths: list[int],
    concurrency: int,
    interval: float,
) -> tuple[list[float], int, float]:
    """连续批处理：按固定间隔陆续发出，最多 concurrency 个在飞。"""
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    counter = {"tokens": 0}
    tasks = []

    async def wrapped(n_tokens: int) -> None:
        async with sem:
            latency, produced = await one_request(
                session, url, model, prompt, n_tokens)
            latencies.append(latency)
            counter["tokens"] += produced

    t_start = time.perf_counter()
    for n_tokens in lengths:
        tasks.append(asyncio.create_task(wrapped(n_tokens)))
        await asyncio.sleep(interval)     # ← 模拟请求陆续到达
    await asyncio.gather(*tasks)

    return latencies, counter["tokens"], time.perf_counter() - t_start


async def main() -> None:
    parser = argparse.ArgumentParser(
        description="静态批处理 vs 连续批处理")
    parser.add_argument("--model", default="qwen2.5-1.5b")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--n", type=int, default=32, help="总请求数")
    parser.add_argument("--conc", type=int, default=8, help="并发上限")
    parser.add_argument("--interval", type=float, default=0.05,
                        help="连续模式的请求到达间隔（秒）；"
                             "越小越接近饱和，对比越公平")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    random.seed(args.seed)
    lengths = [random.choice(OUTPUT_LENGTH_CHOICES) for _ in range(args.n)]

    url = f"http://localhost:{args.port}/v1/chat/completions"
    prompt = "请仔细阅读并记住以下内容并回答。" * 40

    print("=" * 70)
    print(f"输出长度分布: {sorted(lengths)}")
    print(f"总请求 {args.n}，并发上限 {args.conc}，到达间隔 {args.interval}s")
    arrival_span = (args.n - 1) * args.interval
    print(f"→ 到达跨度约 {arrival_span:.2f}s "
          f"（若处理时间显著小于它，说明系统未饱和）")
    print("=" * 70)

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=900)
    ) as session:
        # 预热
        await one_request(session, url, args.model, "你好", 8)

        lat_a, tok_a, wall_a = await run_static(
            session, url, args.model, prompt, lengths, args.conc)
        print("\n【A 静态批处理】")
        print(f"  总耗时     {wall_a:>8.2f} s")
        print(f"  吞吐       {tok_a / wall_a:>8.1f} tok/s")
        print(f"  平均延迟   {statistics.mean(lat_a) * 1000:>8.1f} ms")
        print(f"  P95 延迟   {percentile(lat_a, 95) * 1000:>8.1f} ms")

        lat_b, tok_b, wall_b = await run_continuous(
            session, url, args.model, prompt, lengths,
            args.conc, args.interval)
        print(f"\n【B 连续批处理】（间隔 {args.interval}s）")
        print(f"  总耗时     {wall_b:>8.2f} s")
        print(f"  吞吐       {tok_b / wall_b:>8.1f} tok/s")
        print(f"  平均延迟   {statistics.mean(lat_b) * 1000:>8.1f} ms")
        print(f"  P95 延迟   {percentile(lat_b, 95) * 1000:>8.1f} ms")

        ratio_throughput = (tok_b / wall_b) / (tok_a / wall_a)
        ratio_p95 = percentile(lat_b, 95) / percentile(lat_a, 95)

        print("\n" + "=" * 70)
        print(f"  吞吐比     B/A = {ratio_throughput:>6.2f}×")
        print(f"  P95 延迟   B/A = {ratio_p95:>6.2f}×")
        if arrival_span > wall_a * 1.2:
            print("\n  ⚠️  到达跨度明显大于 A 的处理时间：系统可能未饱和，")
            print("     此时 B 的吞吐被到达率稀释，结论不可信。")
            print("     请减小 --interval 后重测。")
        print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
