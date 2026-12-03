#!/usr/bin/env python3
"""跨精度困惑度（Perplexity）对比。

目的
----
量化能加速推理，但会损失精度。本脚本用**困惑度**量化这个代价：
在同一批固定文本上，让不同精度的模型分别评分，比较平均对数概率。

为什么必须用同一批 token
------------------------
错误做法是把模型 A 生成的文本算 PPL、模型 B 生成的文本也算 PPL 再比较——
两边的文本不同，无法归因。

正确做法是固定文本，让不同模型给**同一段 token 序列**打分，
唯一变量才是模型本身。

方法与实现
----------
vLLM 的 ``/v1/completions`` 支持 ``prompt_logprobs`` 参数，
返回 prompt 中每个 token 的对数概率。于是::

    PPL = exp( -1/N × Σ log P(token_i | token_<i) )
    mean_logprob = (Σ log P) / N
    PPL = exp(-mean_logprob)

注意事项
--------
1. 必须 ``temperature=0`` 保证确定性。
2. ``prompt_logprobs`` 的第 0 个元素是 ``null``（首 token 没有上下文），要跳过。
3. 概率为 0 的 token 其 logprob 为 ``-inf``，会让 PPL 变成无穷，须用
   ``math.isfinite`` 过滤。**但这会引入偏差**：不同模型跳过的 token 数不同，
   导致两边实际参与平均的 token 集合不一致（实测最多差 11 个 token）。
   因此本脚本会打印每个样本实际使用的 token 数，便于判断可比性。

用法
----
::

    # 基线 + 某一量化版本（两个服务同时跑在不同端口）
    python ppl.py --targets fp16:8000:qwen2.5-1.5b int4:8002:qwen25-int4

    # 参数格式：名称:端口:模型名
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.error
import urllib.request

#: 固定评测文本。覆盖自然语言、专业术语、英文、代码四种类型——
#: 量化对不同类型文本的影响可能不同（实测代码类受害最深）。
SAMPLES = [
    # 中文散文
    "秋天到了，校园里的梧桐叶开始变黄。傍晚的时候，风从操场那边吹过来，"
    "卷起几片落叶，在空中打了两个转，又缓缓落在跑道上。有学生抱着书从图书馆出来，"
    "低头看着手机，走过那片斑驳的树影。天边的云被夕阳染成了橙红色，"
    "远处的教学楼只剩下一个模糊的轮廓，窗子里零星亮着几盏灯。",

    # 中文技术说明
    "KV Cache 是一种用于加速大语言模型自回归生成的缓存机制。在解码阶段，"
    "模型每生成一个 token，都需要计算它与全部历史 token 的注意力。如果每次都重新计算"
    "历史部分的 Key 和 Value，会造成大量重复运算。因此可以把每一层历史上已经算好的 "
    "Key 和 Value 保存下来，后续步骤直接复用，只计算新 token 的部分。"
    "这样可以显著减少计算量，但代价是需要额外的显存来存储这些缓存。",

    # 英文
    "The key observation behind paged attention is that the memory used by "
    "language model serving is largely dominated by the key-value cache. "
    "Unlike traditional deep learning workloads, the KV cache is dynamic in size "
    "and its lifetime is not known in advance. Existing systems tend to over-provision "
    "memory to accommodate the worst case, which results in substantial internal and "
    "external fragmentation. By splitting the cache into fixed-size blocks and using "
    "a block table to map logical positions to physical blocks, fragmentation can be "
    "reduced to a negligible level.",

    # 代码
    "def compute_attention(query, key, value, mask=None):\n"
    "    scale = key.shape[-1] ** -0.5\n"
    "    scores = query @ key.transpose(-2, -1) * scale\n"
    "    if mask is not None:\n"
    "        scores = scores.masked_fill(mask, float('-inf'))\n"
    "    weights = scores.softmax(dim=-1)\n"
    "    return weights @ value, weights\n",
]


def post_json(url: str, payload: dict, timeout: int = 180) -> dict:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def perplexity(text: str, port: int, model: str) -> tuple[float, int, float]:
    """返回 (PPL, 参与计算的 token 数, 平均对数概率)。"""
    url = f"http://localhost:{port}/v1/completions"
    payload = {
        "model": model,
        "prompt": text,
        # 只要 prompt_logprobs，不需要真的生成
        "max_tokens": 1,
        "temperature": 0.0,
        "prompt_logprobs": 1,
    }
    data = post_json(url, payload)

    prompt_logprobs = data["choices"][0].get("prompt_logprobs")
    if prompt_logprobs is None:
        raise RuntimeError(
            "服务未返回 prompt_logprobs；该版本的 vLLM 可能不支持此参数")

    logprobs: list[float] = []
    for item in prompt_logprobs:
        if not item:
            # 首 token 无上下文，或该位置 logprob 为 -inf
            continue
        # item 形如 {token_id: {"logprob": x, "rank": 1, ...}}
        for _token_id, info in item.items():
            lp = info.get("logprob")
            if lp is not None and math.isfinite(lp):
                logprobs.append(lp)

    if not logprobs:
        raise RuntimeError("没有取到有效的 logprob")

    mean_lp = sum(logprobs) / len(logprobs)
    return math.exp(-mean_lp), len(logprobs), mean_lp


def main() -> None:
    parser = argparse.ArgumentParser(
        description="跨精度困惑度对比（PPL 越低越好）")
    parser.add_argument(
        "--targets", nargs="+", required=True,
        help="待评测目标，格式为 名称:端口:模型名 ...")
    args = parser.parse_args()

    targets: list[tuple[str, int, str]] = []
    for raw in args.targets:
        parts = raw.split(":")
        if len(parts) != 3:
            sys.exit(f"参数格式错误: {raw}（应为 名称:端口:模型名）")
        name, port, model = parts
        targets.append((name, int(port), model))

    print("=" * 78)
    print("跨精度困惑度对比（Perplexity，越低越好）")
    print("=" * 78)

    results: dict[str, list[float]] = {}
    token_counts: dict[str, list[int]] = {}

    for name, port, model in targets:
        print(f"\n[{name}]  port={port}  model={model}")
        ppls: list[float] = []
        counts: list[int] = []
        for idx, text in enumerate(SAMPLES, 1):
            try:
                ppl, n_tok, mean_lp = perplexity(text, port, model)
            except (urllib.error.URLError, RuntimeError, KeyError) as exc:
                print(f"  样本{idx}: 失败 {type(exc).__name__}: {exc}")
                continue
            ppls.append(ppl)
            counts.append(n_tok)
            print(f"  样本{idx}: PPL={ppl:8.3f}  tokens={n_tok:4d}  "
                  f"mean_logprob={mean_lp:+.4f}")
        if ppls:
            results[name] = ppls
            token_counts[name] = counts

    if not results:
        sys.exit("所有目标都评测失败")

    # ---------------- 汇总 ----------------
    print("\n" + "=" * 78)
    header = f"{'样本':<8}" + "".join(f"{t[0]:>17}" for t in targets)
    print(header)
    print("-" * len(header))

    for idx in range(len(SAMPLES)):
        row = f"样本{idx+1:<5}"
        for name, *_ in targets:
            vals = results.get(name, [])
            row += f"{vals[idx]:>17.3f}" if idx < len(vals) else f"{'-':>17}"
        print(row)

    # token 数对照——判断可比性的关键
    print()
    row = f"{'token数':<8}"
    for name, *_ in targets:
        counts = token_counts.get(name, [])
        row += f"{counts[idx] if idx < len(counts) else 0:>17d}" \
            if counts else f"{'-':>17}"
    print(f"{'（样本1）':<8}" + "".join(
        f"{token_counts.get(n, ['-'])[0]:>17}" for n, *_ in targets))

    # 平均
    averages: dict[str, float] = {}
    row = f"{'平均':<8}"
    for name, *_ in targets:
        if name in results:
            avg = sum(results[name]) / len(results[name])
            averages[name] = avg
            row += f"{avg:>17.3f}"
        else:
            row += f"{'-':>17}"
    print(row)

    # 相对第一个目标（基线）的退化
    baseline_name = next((t[0] for t in targets if t[0] in averages), None)
    if baseline_name:
        base = averages[baseline_name]
        print()
        row = f"{'相对基线':<8}"
        for name, *_ in targets:
            if name in averages:
                row += f"{(averages[name] / base - 1) * 100:>16.1f}%"
            else:
                row += f"{'-':>17}"
        print(row)

    out = "ppl_results.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({
            "targets": [t[0] for t in targets],
            "samples": len(SAMPLES),
            "average_ppl": averages,
            "per_sample": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\n结果已保存: {out}")


if __name__ == "__main__":
    main()
