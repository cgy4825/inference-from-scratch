#!/usr/bin/env python3
"""vLLM 推理性能压测：并发扫描与上下文扫描。

两种模式
--------
``--mode conc``
    固定 prompt 长度，改变并发数。
    用于观察吞吐的扩展性与扩展效率。

``--mode length``
    固定并发数，改变 prompt 长度。
    用于观察 TTFT / TPOT 随上下文的变化，进而定位瓶颈转移点。

指标定义
--------
TTFT (Time To First Token)
    从请求发出到首个输出 token 到达的时间。反映 prefill 阶段的性能。
    单位 ms。

TPOT (Time Per Output Token)
    首个 token 之后，平均每生成一个 token 所需的时间::

        TPOT = (总耗时 - TTFT) / (输出 token 数 - 1)

    反映 decode 阶段的性能。单位 ms。

吞吐 (Throughput)
    所有请求的输出 token 总数 / 墙钟时间。单位 tok/s。

扩展效率 (Scaling Efficiency)
    ``吞吐(N) / (N × 吞吐(1))``。
    理想线性扩展时为 100%，越低说明批处理的边际收益越小。

测量方法
--------
每个配置执行 1 次预热 + 3 次重复，取**中位数**。

预热不可省略：vLLM 首次处理某个 batch shape 时会捕获 CUDA graph，
首轮 TTFT 会明显偏高（实测可达 3 倍）。更严格的做法是让预热使用
与正式测量相同的 batch shape 与输出长度。

用法
----
::

    # 启动服务（另开一个终端）
    vllm serve /path/to/Qwen2.5-1.5B-Instruct \\
        --served-model-name qwen2.5-1.5b \\
        --host 0.0.0.0 --port 8000 --max-model-len 32768

    # 并发扫描
    BENCH_MODEL=qwen2.5-1.5b BENCH_PORT=8000 python bench.py --mode conc

    # 上下文扫描
    BENCH_MODEL=qwen2.5-1.5b BENCH_PORT=8000 python bench.py --mode length

输出
----
- 终端打印每轮明细与汇总表
- CSV 文件 ``bench_<mode>_<gpu>_<model>.csv``
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import statistics
import sys
import time
from typing import Any

import aiohttp

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------

#: 服务地址由环境变量提供，便于同一份脚本压测不同精度/不同端口的服务。
PORT = os.environ.get("BENCH_PORT", "8000")
MODEL = os.environ.get("BENCH_MODEL", "qwen2.5-1.5b")
URL = f"http://localhost:{PORT}/v1/chat/completions"

#: 并发扫描的取值
CONCURRENCY_LEVELS = [1, 2, 4, 8, 16]

#: 上下文扫描的 prompt 长度（字符数，约等于 token 数）
LENGTH_LEVELS = [500, 2000, 8000, 16000]

#: 每次测量的重复次数（取中位数）
REPETITIONS = 3


# ---------------------------------------------------------------------------
# 请求与测量
# ---------------------------------------------------------------------------


def make_prompt(n_chars: int) -> str:
    """构造指定字符数左右的 prompt。

    用固定文本重复拼接，保证不同实验之间 prompt 内容一致——
    这样跨实验、跨硬件的对比才有意义。
    """
    base = (
        "你在一个推理性能测试场景中。请仔细阅读下面的内容，"
        "然后回答后面的问题。以下是背景材料："
        "大语言模型的推理过程分为两个阶段，预填充阶段和生成阶段。"
        "预填充阶段并行处理全部输入 token，生成阶段逐个输出 token。"
        "两个阶段的性能瓶颈不同，前者主要受算力约束，后者主要受显存带宽约束。"
    )
    repeated = base * (n_chars // len(base) + 1)
    return repeated[:n_chars]


async def one_request(
    session: aiohttp.ClientSession,
    prompt: str,
    max_tokens: int,
) -> tuple[float, float, int]:
    """发一个流式请求，返回 (ttft, total, n_output_tokens)。

    流式模式下逐块读取 SSE，首个带 content 的块到达时记下 TTFT。
    """
    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        # 固定输出长度，使不同配置的 token 数可比
        "ignore_eos": True,
        # 贪心解码，避免采样引入的方差
        "temperature": 0.0,
        "stream": True,
    }

    t0 = time.perf_counter()
    ttft: float | None = None
    n_tok = 0

    async with session.post(URL, json=payload) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            # SSE 格式：每行以 "data: " 开头
            if not raw.startswith(b"data: "):
                continue
            chunk = raw[6:].strip()
            if chunk == b"[DONE]":
                break
            try:
                obj = json.loads(chunk)
            except json.JSONDecodeError:
                continue

            # 注意：vLLM 在 stream_options.include_usage 的最后一个块里会返回
            # "choices": []。直接取 [0] 会 IndexError，必须先判空。
            choices = obj.get("choices") or []
            if not choices:
                continue

            delta = choices[0].get("delta") or {}
            if delta.get("content"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                n_tok += 1

    total = time.perf_counter() - t0
    # 极端情况下（如服务异常）可能拿不到首 token，此时退化成总耗时
    return (ttft if ttft is not None else total), total, n_tok


async def run_batch(
    session: aiohttp.ClientSession,
    concurrency: int,
    prompt: str,
    max_tokens: int,
) -> dict[str, float]:
    """同时发出 `concurrency` 个请求，返回该配置的中位数指标。"""
    t_wall_start = time.perf_counter()

    results = await asyncio.gather(*[
        one_request(session, prompt, max_tokens)
        for _ in range(concurrency)
    ])

    wall = time.perf_counter() - t_wall_start

    ttfts = [r[0] for r in results]
    totals = [r[1] for r in results]
    n_tokens = sum(r[2] for r in results)

    # TPOT：用每个请求自己的 (总耗时 - TTFT) / (token 数 - 1)
    tpots = [
        (tot - tft) / (n - 1) if n > 1 else 0.0
        for tft, tot, n in results
    ]

    return {
        "ttft": statistics.median(ttfts) * 1000,      # ms
        "tpot": statistics.median(tpots) * 1000,      # ms
        "throughput": n_tokens / wall,                # tok/s
        "wall": wall,                                 # s
    }


# ---------------------------------------------------------------------------
# 两种实验模式
# ---------------------------------------------------------------------------


async def experiment_concurrency(
    session: aiohttp.ClientSession,
    prompt_chars: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """并发扫描。"""
    print("=== 实验1: 变并发（固定 prompt 长度，输出 %d token）===\n" % max_tokens)
    prompt = make_prompt(prompt_chars)

    rows: list[dict[str, Any]] = []
    baseline_throughput: float | None = None

    for conc in CONCURRENCY_LEVELS:
        # --- 预热 ---
        await run_batch(session, conc, prompt, max_tokens)

        # --- 正式测量：REPETITIONS 次取中位数 ---
        reps = [await run_batch(session, conc, prompt, max_tokens)
                for _ in range(REPETITIONS)]
        ttft = statistics.median(r["ttft"] for r in reps)
        tpot = statistics.median(r["tpot"] for r in reps)
        thru = statistics.median(r["throughput"] for r in reps)
        wall = statistics.median(r["wall"] for r in reps)

        print(f"并发={conc:>2}  " +
              "  ".join(f"rep{i+1}: ttft={r['ttft']:.1f} tpot={r['tpot']:.1f} "
                        f"thru={r['throughput']:.1f}" for i, r in enumerate(reps)))

        if baseline_throughput is None:
            baseline_throughput = thru

        # 扩展效率：实测吞吐 / 理想线性吞吐
        efficiency = thru / (baseline_throughput * conc)

        rows.append({
            "concurrency": conc,
            "ttft_ms": ttft,
            "tpot_ms": tpot,
            "throughput": thru,
            "wall_s": wall,
            "efficiency": efficiency,
        })
        print(f"         → 中位 ttft={ttft:.1f}ms tpot={tpot:.1f}ms "
              f"thru={thru:.1f}tok/s 扩展效率={efficiency*100:.1f}%\n")

    return rows


async def experiment_context_length(
    session: aiohttp.ClientSession,
    concurrency: int,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """上下文长度扫描。"""
    print(f"=== 实验2: 变上下文长度（并发={concurrency}, 输出{max_tokens} token）===\n")

    rows: list[dict[str, Any]] = []

    for n_chars in LENGTH_LEVELS:
        prompt = make_prompt(n_chars)

        # --- 预热 ---
        await run_batch(session, concurrency, prompt, max_tokens)

        # --- 正式测量 ---
        reps = [await run_batch(session, concurrency, prompt, max_tokens)
                for _ in range(REPETITIONS)]
        ttft = statistics.median(r["ttft"] for r in reps)
        tpot = statistics.median(r["tpot"] for r in reps)
        thru = statistics.median(r["throughput"] for r in reps)
        wall = statistics.median(r["wall"] for r in reps)

        print(f"上下文≈{n_chars}字")
        for i, r in enumerate(reps):
            print(f"    rep{i+1}: ttft={r['ttft']:.1f}ms tpot={r['tpot']:.1f}ms "
                  f"thru={r['throughput']:.1f}tok/s wall={r['wall']:.2f}s")
        print()

        rows.append({
            "prompt_chars": n_chars,
            "concurrency": concurrency,
            "ttft_ms": ttft,
            "tpot_ms": tpot,
            "throughput": thru,
            "wall_s": wall,
        })

    return rows


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------


def print_summary(mode: str, rows: list[dict[str, Any]]) -> None:
    print("=" * 70)
    if mode == "conc":
        print(f"{'并发':>6} {'TTFT(ms)':>11} {'TPOT(ms)':>11} "
              f"{'吞吐(tok/s)':>13} {'扩展效率':>10}")
        print("-" * 70)
        for r in rows:
            print(f"{r['concurrency']:>6} {r['ttft_ms']:>11.1f} {r['tpot_ms']:>11.1f} "
                  f"{r['throughput']:>13.1f} {r['efficiency']*100:>9.1f}%")
    else:
        print(f"{'并发':>6} {'prompt':>8} {'TTFT(ms)':>11} {'TPOT(ms)':>11} "
              f"{'吞吐(tok/s)':>13}")
        print("-" * 70)
        for r in rows:
            print(f"{r['concurrency']:>6} {r['prompt_chars']:>8} "
                  f"{r['ttft_ms']:>11.1f} {r['tpot_ms']:>11.1f} "
                  f"{r['throughput']:>13.1f}")
    print("=" * 70)


def gpu_tag() -> str:
    """文件名里带上 GPU 型号，避免换硬件后同名文件互相覆盖。"""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            return name.replace("NVIDIA ", "").replace(" ", "")
    except Exception:
        pass
    return "cpu"


def save_csv(mode: str, rows: list[dict[str, Any]]) -> str:
    safe_model = MODEL.replace("/", "_")
    filename = f"bench_{mode}_{gpu_tag()}_{safe_model}.csv"
    with open(filename, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return filename


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------


async def main() -> None:
    parser = argparse.ArgumentParser(description="vLLM 推理性能压测")
    parser.add_argument("--mode", choices=["conc", "length"], default="conc",
                        help="conc=并发扫描, length=上下文扫描")
    parser.add_argument("--prompt-chars", type=int, default=500,
                        help="并发模式下使用的 prompt 长度（字符）")
    parser.add_argument("--max-tokens", type=int, default=128,
                        help="每个请求的输出 token 数")
    parser.add_argument("--concurrency", type=int, default=8,
                        help="上下文模式下使用的并发数")
    args = parser.parse_args()

    print(f"目标服务: {URL}")
    print(f"模型名  : {MODEL}\n")

    # 先确认服务可达，避免长时间等待后才发现地址写错
    try:
        async with aiohttp.ClientSession() as probe:
            async with probe.get(
                f"http://localhost:{PORT}/v1/models", timeout=aiohttp.ClientTimeout(total=5)
            ) as resp:
                resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"无法连接 {URL}，请确认 vLLM 服务已启动。\n原因: {exc}")

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=600)
    ) as session:
        if args.mode == "conc":
            rows = await experiment_concurrency(
                session, args.prompt_chars, args.max_tokens)
        else:
            rows = await experiment_context_length(
                session, args.concurrency, args.max_tokens)

    print()
    print_summary(args.mode, rows)
    filename = save_csv(args.mode, rows)
    print(f"\n结果已保存: {filename}")


if __name__ == "__main__":
    asyncio.run(main())
