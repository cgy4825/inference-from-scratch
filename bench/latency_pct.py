#!/usr/bin/env python3
"""延迟分布测量：P50 / P90 / P95 / P99。

为什么看尾延迟
--------------
平均值会骗人。两个服务的平均延迟可能一样，但一个稳定、另一个
有 5% 的请求特别慢——用户感受完全不同。

生产环境的 SLA 一般写百分位（"P99 < 500 ms"），而不是平均值。

本脚本同时记录 TTFT 与端到端延迟的完整分布。

用法
----
::

    python latency_pct.py --conc 8  --total 64
    python latency_pct.py --conc 32 --total 128

说明
----
本脚本用 ``ignore_eos=True`` 固定输出长度，好处是各请求工作量可比，
代价是**尾延迟会被系统性低估**——真实场景中输出长度可变，
P99/P50 会明显大于这里测到的值。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import aiohttp


def percentile(values: list[float], p: float) -> float:
    """线性插值百分位（与 numpy.percentile 的默认行为一致）。"""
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
    sem: asyncio.Semaphore,
) -> tuple[float, float, int]:
    """受 semaphore 限流的一个请求，返回 (ttft, total, n_tokens)。"""
    async with sem:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "ignore_eos": True,
            "stream": True,
        }

        t0 = time.perf_counter()
        ttft: float | None = None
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
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    n_tok += 1

        total = time.perf_counter() - t0
        return (ttft if ttft is not None else total), total, n_tok


def show_distribution(label: str, values: list[float]) -> None:
    """打印单个指标的百分位表（单位 ms）。"""
    print(f"\n{label}")
    print(f"  平均   {statistics.mean(values) * 1000:>9.1f} ms")
    for p in (50, 90, 95, 99):
        print(f"  P{p:<5} {percentile(values, p) * 1000:>9.1f} ms")
    print(f"  最大   {max(values) * 1000:>9.1f} ms")


async def main() -> None:
    parser = argparse.ArgumentParser(description="延迟分布测量")
    parser.add_argument("--model", default="qwen2.5-1.5b")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--conc", type=int, default=8, help="并发上限")
    parser.add_argument("--total", type=int, default=64, help="总请求数")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--prompt-chars", type=int, default=500)
    args = parser.parse_args()

    url = f"http://localhost:{args.port}/v1/chat/completions"
    base = "请仔细阅读并记住以下内容，稍后我会提问。" * (args.prompt_chars // 20 + 1)
    prompt = base[:args.prompt_chars]

    sem = asyncio.Semaphore(args.conc)

    print("=" * 64)
    print(f"延迟分布：并发={args.conc}, 总请求={args.total}, "
          f"输出={args.max_tokens} token")
    print("=" * 64)

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=600)
    ) as session:
        # 预热
        await one_request(session, url, args.model, "你好", 8,
                          asyncio.Semaphore(1))

        t_wall = time.perf_counter()
        results = await asyncio.gather(*[
            one_request(session, url, args.model, prompt,
                        args.max_tokens, sem)
            for _ in range(args.total)
        ])
        wall = time.perf_counter() - t_wall

    ttfts = [r[0] for r in results]
    totals = [r[1] for r in results]
    n_tokens = sum(r[2] for r in results)

    show_distribution("TTFT", ttfts)
    show_distribution("端到端延迟", totals)

    print(f"\n总吞吐: {n_tokens / wall:.1f} tok/s   (wall={wall:.2f}s)")
    print(f"P99/P50（端到端）= "
          f"{percentile(totals, 99) / percentile(totals, 50):.2f}")


if __name__ == "__main__":
    asyncio.run(main())
