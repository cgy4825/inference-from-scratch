#!/usr/bin/env python3
"""Prefix Caching 效果测量（单前缀长度）。

场景
----
模拟 agent / 多轮对话负载：请求带一段**很长的共享前缀**
（系统提示词 + 工具定义），只有尾部一小段不同。

原理
----
vLLM 的 prefix caching 以 block（默认 16 token）为单位对前缀做哈希缓存。
当新请求的前缀与已缓存 block 匹配时，直接用现成的 KV Cache，
跳过这部分 prefill。

于是::

    无缓存：TTFT ≈ 固定开销 + prefill(全部 token)
    有缓存：TTFT ≈ 固定开销 + prefill(仅新增 token)

本脚本串行发 N 个请求，第 1 个是 cache miss，后续应为 cache hit，
比较两者的 TTFT 即可看出收益。

⚠️ 测量陷阱
-----------
prefix cache 有淘汰但不立即清空。若服务已运行一段时间，
"第 1 个请求"可能命中了之前留下的缓存，不再是真正的冷启动。

→ **测缓存效果前必须重启服务**，否则 MISS 会被低估。

对照实验
--------
要证明"收益来自缓存"，需要在关闭缓存的条件下重测::

    vllm serve ... --no-enable-prefix-caching

用法
----
::

    python prefix_cache.py --port 8000 --model qwen2.5-1.5b \\
        --prefix-chars 8000 --n-req 6
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time

import aiohttp

#: 模拟 agent 系统的固定前缀内容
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


def make_prefix(n_chars: int) -> str:
    """把系统提示词重复拼接并截断到指定字符数。"""
    text = SYSTEM_PROMPT
    while len(text) < n_chars:
        text += SYSTEM_PROMPT
    return text[:n_chars]


async def one_request(
    session: aiohttp.ClientSession,
    prompt: str,
    max_tokens: int,
) -> float:
    """发一个流式请求，返回 TTFT（秒）。拿到首 token 就断开。"""
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
    }

    t0 = time.perf_counter()
    async with session.post(URL, json=payload) as resp:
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


async def run(port: int, model: str, prefix_chars: int, n_req: int,
              max_tokens: int) -> None:
    prefix = make_prefix(prefix_chars)

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=300)
    ) as session:
        # 预热：避免首次 CUDA graph 捕获污染数据
        await one_request(session, "你好", 8)

        print(f"\n前缀长度 ≈ {prefix_chars} 字符，共 {n_req} 个请求（串行）")
        print(f"{'请求':>4} {'TTFT(ms)':>12}  备注")
        print("-" * 46)

        ttfts: list[float] = []
        for i in range(n_req):
            prompt = (prefix +
                      f"\n\n问题 {i + 1}：请用一句话说明第 {i + 1} 条工作流程的要求。")
            ttft = await one_request(session, prompt, max_tokens)
            ttfts.append(ttft)
            note = "cache MISS（需算完整个前缀）" if i == 0 else "cache HIT（只需算后缀）"
            print(f"{i + 1:>4} {ttft * 1000:>12.1f}  {note}")

    miss = ttfts[0]
    hit_median = statistics.median(ttfts[1:]) if len(ttfts) > 1 else miss

    print("-" * 46)
    print(f"  MISS    : {miss * 1000:>8.1f} ms")
    print(f"  HIT 中位: {hit_median * 1000:>8.1f} ms")
    print(f"  加速比  : {miss / hit_median:>8.2f}×")


async def main() -> None:
    global URL  # noqa: PLW0603

    parser = argparse.ArgumentParser(description="Prefix Caching 效果测量")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--model", default="qwen2.5-1.5b")
    parser.add_argument("--prefix-chars", type=int, default=8000,
                        help="共享前缀的字符数")
    parser.add_argument("--n-req", type=int, default=6,
                        help="串行发送的请求数")
    parser.add_argument("--max-tokens", type=int, default=24)
    args = parser.parse_args()

    URL = f"http://localhost:{args.port}/v1/chat/completions"

    print("=" * 58)
    print(f"Prefix Caching 效果测量  (port={args.port}, model={args.model})")
    print("=" * 58)

    await run(args.port, args.model, args.prefix_chars,
              args.n_req, args.max_tokens)


if __name__ == "__main__":
    asyncio.run(main())
