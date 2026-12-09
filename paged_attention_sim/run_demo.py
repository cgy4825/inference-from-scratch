#!/usr/bin/env python3
"""模拟器入口：跑一个场景，打印对比，并生成可交互的 HTML 播放器。

用法
----
在仓库根目录执行::

    python -m paged_attention_sim.run_demo
    python -m paged_attention_sim.run_demo --scenario stress
    python -m paged_attention_sim.run_demo --out paged_attention_sim/out/demo.html

也可以直接跑::

    python paged_attention_sim/run_demo.py
"""

from __future__ import annotations

import argparse
import pathlib
import sys

# 支持"直接运行脚本"（此时相对导入不可用）
if __package__ in (None, ""):
    _ROOT = pathlib.Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_ROOT))
    from paged_attention_sim.sim.scenarios import (  # type: ignore
        Scenario, compare, print_summary,
    )
    from paged_attention_sim.viz.player import (  # type: ignore
        build_frames, write_player_html,
    )
else:
    from .sim.scenarios import Scenario, compare, print_summary
    from .viz.player import build_frames, write_player_html


# ---------------------------------------------------------------------------
# 预置场景
# ---------------------------------------------------------------------------
# 共同点：峰值需求 <= 物理容量，保证两种分配器都能把任务跑完，
# 这样对比才聚焦在"同样完成任务时，谁更省显存"上。

SCENARIOS = {
    # 主场景：6 个请求，max_len 是 prompt 的 4 倍 → 连续分配会预留大量空块
    "basic": Scenario(
        name="basic",
        description="6 个请求，每个需 max_len=128 token（8 块），"
                    "但 prompt 只有 32 token（2 块）",
        total_blocks=48, block_size=16,
        n_requests=6, prompt_len=32, max_len=128,
        arrival_interval=2,
    ),

    # 长上下文：max_len 是 prompt 的 8 倍 → 内部碎片更极端
    "longctx": Scenario(
        name="longctx",
        description="max_len 是 prompt 的 8 倍，内部碎片最严重的情形",
        total_blocks=48, block_size=16,
        n_requests=6, prompt_len=32, max_len=256,
        arrival_interval=3,
    ),

    # 多请求：12 个短请求，观察块池被切成很多小块时的表现
    "many": Scenario(
        name="many",
        description="12 个请求，每块只有 32 token 的高峰需求",
        total_blocks=48, block_size=16,
        n_requests=12, prompt_len=16, max_len=32,
        arrival_interval=1,
    ),

    # 压力场景：故意让峰值需求超过容量，用来演示"无抢占会死锁"
    "deadlock": Scenario(
        name="deadlock",
        description="峰值需求超过容量。分页分配器不会抢占，因此会卡死——"
                    "这正是论文 §4.5 要解决的问题",
        total_blocks=24, block_size=16,
        n_requests=6, prompt_len=32, max_len=128,
        arrival_interval=2,
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description="PagedAttention KV Cache 模拟器")
    ap.add_argument("--scenario", default="basic", choices=sorted(SCENARIOS),
                    help="预置场景名")
    ap.add_argument("--out", default="paged_attention_sim/out/demo.html",
                    help="HTML 输出路径")
    args = ap.parse_args()

    sc = SCENARIOS[args.scenario]

    print(f"\n运行场景: {sc.name}")
    snaps_a, snaps_b, summary = compare(sc)
    print_summary(summary, sc)

    frames = build_frames(snaps_a, snaps_b)
    subtitle = (
        f"场景 {sc.name} · {len(frames)} 帧 · "
        f"{sc.total_blocks} blocks × {sc.block_size} tokens = "
        f"{sc.total_capacity_tokens} token 容量 · "
        f"{sc.n_requests} 个请求（prompt {sc.prompt_len} → max_len {sc.max_len}）"
    )
    path = write_player_html(
        frames,
        args.out,
        title="PagedAttention KV Cache 模拟器：连续分配 vs 分页分配",
        subtitle=subtitle,
    )
    print(f"\n交互式播放器已生成: {path}")
    print("\n操作方式：")
    print("  ▶ 播放 / ⏸ 暂停      ← 上一步 / 下一步")
    print("  ⟲ 回到开始            拖动进度条跳转")
    print("  空格 = 播放暂停        ←/→ 键 = 单步")
    print("  右上角下拉 = 调速（0.5× ~ 4×）")


if __name__ == "__main__":
    main()
