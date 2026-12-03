#!/usr/bin/env python3
"""Prefix Caching：前缀长度扫描。

对每个前缀长度，发 1 个冷请求 + N 个热请求，记录 MISS 与 HIT 的 TTFT。

为什么这个实验比单点 A/B 更有说服力
------------------------------------
如果**没有** prefix caching，每个请求都要重算整个前缀，
MISS 与 HIT 的 TTFT 应该**一起随前缀长度线性增长**。

如果**有** prefix caching，HIT 只算后缀：

- MISS 随长度线性增长（要 prefill 全部 token）
- HIT 只缓慢增长（仅 tokenization 与 block 管理这类 O(L) 但非计算的成本）

**"一条陡、一条缓"这个形态本身就是缓存生效的证据。**

线性拟合后可得::

    MISS ≈ a + b_miss × L
    HIT  ≈ a + b_hit  × L

    b_miss / b_hit ≈ 加速比的理论上限

实测（Qwen2.5-1.5B, RTX 4090）：b_miss ≈ 0.0223 ms/字符，
b_hit ≈ 0.0036 ms/字符，比值约 6.2，而 16K 字符时实测加速比 4.71×。

隔离不同长度的缓存
------------------
各长度的前缀开头用不同标签（``【场景L】``），
保证它们的第一个 block 哈希不同 → 互不命中，测量互相独立。

用法
----
::

    python prefix_sweep.py --port 8000 --model qwen2.5-1.5b
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import statistics
import time

import aiohttp

#: 待扫描的前缀长度（字符）
LENGTHS = [500, 1000, 2000, 4000, 8000, 16000]

#: 每个长度下，除冷请求外再发几个热请求
N_HIT = 3

SYSTEM_PROMPT = """你是一个专业的 AI 助手，请严格遵守以下工作规范。

【工作流程】
1. 首先理解用户意图，判断是否需要调用工具。
2. 如果需要查询信息，优先使用 search 工具。
3. 如果需要计算，优先使用 calculator 工具。
4. 回答必须基于事实，不确定时明确说明，不得臆测。

【工具定义】
- search(query: str) -> list[str]：搜索互联网获取信息，返回结果摘要列表。
- calculator(expr: str) -> float：计算数学表达式，支持四则运算与常见函数。
- read_file(path: str) -> str：读取指定路径的本地文件内容。
- write_file(path: str, content: str) -> bool：写入文件，成功返回 True。

【输出规范】
- 使用 Markdown 格式组织回答。
- 代码块需标注语言。
- 重要结论加粗。
- 列表不超过 5 项，避免冗长。

【安全规范】
- 不执行任何危险操作。
- 不泄露敏感信息与隐私数据。
- 不生成违法违规内容。
"""


def make_prefix(n_chars: int, tag: str) -> str:
    """构造带唯一标签的前缀，保证不同长度之间不共享 block。"""
    text = tag + SYSTEM_PROMPT
    while len(text) < n_chars:
        text += SYSTEM_PROMPT
    return text[:n_chars]


async def one_request(
    session: aiohttp.ClientSession,
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> float:
    """返回 TTFT（秒）。"""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }

    t0 = time.perf_counter()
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
                return time.perf_counter() - t0

    return time.perf_counter() - t0


async def main() -> None:
    parser = argparse.ArgumentParser(description="Prefix Caching 长度扫描")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="qwen2.5-1.5b")
    parser.add_argument("--max-tokens", type=int, default=24)
    args = parser.parse_args()

    url = f"http://localhost:{args.port}/v1/chat/completions"

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=600)
    ) as session:
        # 预热
        await one_request(session, url, args.model, "你好", 8)

        print("=" * 72)
        print("Prefix Caching：前缀长度扫描")
        print("=" * 72)
        print(f"{'前缀字符':>10} {'MISS(ms)':>11} {'HIT中位(ms)':>13} {'加速比':>9}")
        print("-" * 72)

        rows: list[tuple[int, float, float, float]] = []

        for length in LENGTHS:
            tag = f"【场景{length}】"
            prefix = make_prefix(length, tag)

            # 冷请求（cache miss）
            miss = await one_request(
                session, url, args.model,
                prefix + "\n\n问题0：请说明第一条工作流程。", args.max_tokens)

            # 热请求（cache hit）
            hits = [
                await one_request(
                    session, url, args.model,
                    prefix + f"\n\n问题{i}：请说明第{i}条工作流程。",
                    args.max_tokens)
                for i in range(1, N_HIT + 1)
            ]
            hit_median = statistics.median(hits)

            speedup = miss / hit_median
            rows.append((length, miss * 1000, hit_median * 1000, speedup))
            print(f"{length:>10} {miss * 1000:>11.1f} "
                  f"{hit_median * 1000:>13.1f} {speedup:>8.2f}×")

        print("-" * 72)

    # 线性拟合：比较两条曲线的斜率
    import numpy as np  # 只在需要拟合时导入，避免无谓依赖

    if len(rows) >= 2:
        lengths = [r[0] for r in rows]
        miss_vals = [r[1] for r in rows]
        hit_vals = [r[2] for r in rows]

        # 去掉最短的一档（固定开销占比过大，会拉低拟合质量）
        idx = 1 if len(rows) > 3 else 0
        slopes = {}
        for name, vals in (("MISS", miss_vals), ("HIT", hit_vals)):
            k, b = np.polyfit(lengths[idx:], vals[idx:], 1)
            slopes[name] = k
            print(f"  线性拟合 {name} ≈ {b:.1f} + {k:.4f} × L   (ms)")

        if slopes["HIT"] > 0:
            print(f"\n  斜率比 = {slopes['MISS'] / slopes['HIT']:.2f} "
                  f"→ 加速比的理论上限")

    out = "prefix_sweep.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["prefix_chars", "miss_ms", "hit_ms", "speedup"])
        for length, miss_ms, hit_ms, speedup in rows:
            writer.writerow([length, f"{miss_ms:.1f}", f"{hit_ms:.1f}",
                             f"{speedup:.2f}"])
    print(f"\n结果已保存: {out}")


if __name__ == "__main__":
    asyncio.run(main())
