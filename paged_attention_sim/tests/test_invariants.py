"""模拟器的不变量测试。

为什么要这个
------------
目前模拟器的正确性依赖"看动画对不对"，这不够。以下不变量必须在**每一步**成立：

  1. 空闲块数 + 已分配块数 == 总块数
  2. 已存 token 数 <= 已分配块容量
  3. 每块的 ref_cnt >= 0
  4. ref_cnt > 0 的块数 == 已分配块数
  5. 每块的 ref_cnt 等于"有多少个请求的块表指向它"
  6. 块表长度与序列长度匹配
  7. 全部完成后，所有块都被归还

其中第 5 条最能抓出引用计数泄漏/多减的问题。

用法::

    python -m paged_attention_sim.tests.test_invariants
"""

from __future__ import annotations

import math
import sys
from typing import Any

from ..sim.core import Engine
from ..sim.scenarios import SCENARIOS, build


def check_snapshots(snaps: list[Any], scenario) -> list[str]:
    """对一份快照序列检查全部不变量，返回错误信息列表。"""
    errs: list[str] = []
    bs = scenario.block_size
    nb = scenario.num_blocks
    contiguous = (scenario.alloc_mode == "contiguous")

    for s in snaps:
        def err(msg: str) -> None:
            errs.append(f"[{scenario.name} step {s.step}] {msg}")

        # --- 1. 守恒 ---
        if s.num_free + s.allocated_blocks != nb:
            err(f"块数不守恒: free={s.num_free} + alloc={s.allocated_blocks} "
                f"!= {nb}")

        # --- 2. token 不超过容量 ---
        if s.used_tokens > s.allocated_blocks * bs:
            err(f"已存 token {s.used_tokens} > 容量 "
                f"{s.allocated_blocks * bs}")

        # --- 3. ref_cnt 非负 ---
        for b in s.blocks:
            if b["ref"] < 0:
                err(f"块 P{b['id']} 的 ref_cnt 为负: {b['ref']}")

        # --- 4. ref>0 的块数 == 已分配块数 ---
        owned = sum(1 for b in s.blocks if b["ref"] > 0)
        if owned != s.allocated_blocks:
            err(f"ref>0 的块数 {owned} != 已分配块数 {s.allocated_blocks}")

        # --- 5. ref_cnt 与块表引用次数一致 ---
        expect: dict[int, int] = {}
        for _rid, ids in s.tables.items():
            for bid in ids:
                expect[bid] = expect.get(bid, 0) + 1
        for b in s.blocks:
            got = b["ref"]
            want = expect.get(b["id"], 0)
            if got != want:
                err(f"块 P{b['id']} 的 ref_cnt={got}，但被块表引用 {want} 次")

        # --- 6. 块表长度与序列长度匹配 ---
        # 分页模式：块数 == ceil(tokens/bs)
        # 连续模式：块数 == ceil(max_len/bs)（预留），因为空间一次性给足
        _check_table_len(s, bs, contiguous, scenario, err)

    # --- 7. 结束时块全部归还（仅当所有请求都完成时）---
    last = snaps[-1]
    all_done = (not last.running) and (not last.waiting)
    if all_done:
        if last.num_free != nb:
            errs.append(f"[{scenario.name} 结束] 全部完成后仍有 "
                        f"{nb - last.num_free} 个块未归还")
    return errs


def _check_table_len(s, bs: int, contiguous: bool, scenario, err) -> None:
    """块表长度检查。"""
    for r in s.running:
        n_blocks = len(s.tables.get(r["id"], []))
        if contiguous:
            want = math.ceil(scenario.max_len / bs)
            if n_blocks != want:
                err(f"req{r['id']} 连续模式块表长度 {n_blocks} != "
                    f"ceil(max_len/bs)={want}")
        else:
            want = math.ceil(r["tokens"] / bs)
            if n_blocks != want:
                err(f"req{r['id']} 分页模式块表长度 {n_blocks} != "
                    f"ceil({r['tokens']}/{bs})={want}")


def test_all_scenarios() -> int:
    """跑遍所有场景的不变量检查。"""
    total_err = 0
    print("=" * 78)
    print("不变量测试：每个场景的每一步都检查")
    print("=" * 78)
    print(f"{'场景':<20}{'步数':>6}{'完成':>6}{'抢占':>6}{'错误':>6}")
    print("-" * 78)

    for name in sorted(SCENARIOS):
        sc = SCENARIOS[name]
        try:
            engine, snaps = build(sc)
        except Exception as exc:  # noqa: BLE001
            print(f"{name:<20}  运行失败: {type(exc).__name__}: {exc}")
            total_err += 1
            continue
        errs = check_snapshots(snaps, sc)
        total_err += len(errs)
        print(f"{name:<20}{len(snaps):>6}{len(engine.scheduler.finished):>6}"
              f"{engine.preemptions:>6}{len(errs):>6}")
        for e in errs[:5]:
            print(f"    {e}")
        if len(errs) > 5:
            print(f"    ...(共 {len(errs)} 条)")

    print("=" * 78)
    if total_err == 0:
        print("✅ 全部通过")
    else:
        print(f"❌ 共 {total_err} 条不变量违反")
    return total_err


def test_preemption_off() -> int:
    """关闭抢占时，抢占次数必须为 0。"""
    print("\n" + "=" * 78)
    print("专项：关闭抢占时不应发生任何抢占")
    print("=" * 78)
    bad = 0
    for name in sorted(SCENARIOS):
        sc = SCENARIOS[name]
        if sc.enable_preemption:
            continue
        engine, snaps = build(sc)
        if engine.preemptions != 0:
            print(f"  ❌ {name}: 关闭抢占但发生了 {engine.preemptions} 次")
            bad += 1
        elif any(s.preemptions for s in snaps):
            print(f"  ❌ {name}: 快照里的抢占计数不为 0")
            bad += 1
        else:
            print(f"  ✅ {name}: 0 次抢占")
    if not bad:
        print("全部通过")
    return bad


def main() -> None:
    e1 = test_all_scenarios()
    e2 = test_preemption_off()
    total = e1 + e2
    print("\n" + "=" * 78)
    print(f"总计 {'✅ 通过' if total == 0 else f'❌ {total} 处失败'}")
    print("=" * 78)
    sys.exit(0 if total == 0 else 1)


if __name__ == "__main__":
    main()
