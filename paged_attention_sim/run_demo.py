#!/usr/bin/env python3
"""模拟器入口。

用法（在仓库根目录）::

    python -m paged_attention_sim.run_demo
    python -m paged_attention_sim.run_demo --scenario burst
    python -m paged_attention_sim.run_demo --print-trace
"""

from __future__ import annotations

import argparse
import pathlib
import sys

if __package__ in (None, ""):
    _ROOT = pathlib.Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(_ROOT))
    from paged_attention_sim.sim.scenarios import (  # type: ignore
        SCENARIOS, build, print_trace,
    )
    from paged_attention_sim.viz.player import (  # type: ignore
        build_frames, write_player_html,
    )
else:
    from .sim.scenarios import SCENARIOS, build, print_trace
    from .viz.player import build_frames, write_player_html


def main() -> None:
    ap = argparse.ArgumentParser(description="PagedAttention KV Cache 模拟器")
    ap.add_argument("--scenario", default="basic", choices=sorted(SCENARIOS))
    ap.add_argument("--out", default=None,
                    help="默认 paged_attention_sim/out/demo_<scenario>.html")
    ap.add_argument("--print-trace", action="store_true",
                    help="在终端打印前 30 步的数据流")
    args = ap.parse_args()

    sc = SCENARIOS[args.scenario]

    print("=" * 78)
    print(f"场景: {sc.name} —— {sc.description}")
    print(f"  物理块 {sc.num_blocks} × {sc.block_size} token "
          f"= 容量 {sc.total_capacity} token")
    print(f"  请求 {sc.n_requests} 个：prompt {sc.prompt_len} → max_len {sc.max_len}"
          f"（每个最多占 {(-(-sc.max_len // sc.block_size))} 块）")
    over = sc.peak_demand_blocks > sc.num_blocks
    print(f"  分配模式 {sc.alloc_mode}"
          + ("  ← 现有系统（预留连续块）" if sc.alloc_mode == "contiguous"
             else "  ← vLLM（按需分页）"))
    print(f"  预留 max_len {sc.max_len} token / 实际生成到 "
          f"{int(sc.max_len * sc.target_ratio)} token"
          + ("  （差额就是内部碎片）" if sc.target_ratio < 1 else ""))
    print(f"  峰值需求 {sc.peak_demand_blocks} 块 / 容量 {sc.num_blocks} 块"
          + ("  ✅ 能容纳" if not over else
             ("  ⚠️ 超出 → 需要抢占" if sc.enable_preemption
              else "  ❌ 超出且抢占已关闭 → 会死锁")))
    print("=" * 78)

    engine, snaps = build(sc)
    print(f"\n共 {len(snaps)} 步")
    print(f"完成 {len(engine.scheduler.finished)} 个请求: "
          f"{[r.req_id for r in engine.scheduler.finished]}")
    print(f"最终空闲块 {engine.pool.num_free} / {sc.num_blocks}")
    if engine.preemptions:
        print(f"抢占 {engine.preemptions} 次，恢复方式 = "
              f"{engine.preempt_mode}")
        if engine.preempt_mode == "swap":
            print(f"  换出搬运 {engine.total_swapped_tokens} token（单向）；"
                  f"往返合计 {engine.total_swapped_tokens * 2} token")
        else:
            print(f"  重新 prefill {engine.total_recompute_tokens} token"
                  f"（prompt + 已生成）")

    if args.print_trace:
        print()
        print_trace(snaps, limit=30)

    frames = build_frames(snaps)
    subtitle = (
        f"场景 {sc.name} · {sc.description} · "
        f"{sc.num_blocks} 物理块 × {sc.block_size} token · "
        f"{sc.n_requests} 个请求 · 共 {len(frames)} 步"
    )
    out = args.out or f"paged_attention_sim/out/demo_{sc.name}.html"
    path = write_player_html(
        frames, out,
        title="PagedAttention KV Cache 模拟器：四个组件如何协作",
        subtitle=subtitle,
    )
    print(f"\n交互式仪表盘已生成: {path}")
    print("\n操作：▶播放/暂停（空格）· ◀▶单步（← →）· 拖动进度条 · 调速")


if __name__ == "__main__":
    main()
