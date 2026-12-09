"""预置工作负载与对比运行。

场景设计说明
------------
由于本版模拟器**尚未实现抢占（preemption）**，如果所有请求的峰值需求之和
超过物理容量，分页分配器会死锁——每个请求都长不大，谁也不完成。

这不是 bug，而是真实问题：vLLM 论文 §4.5 的抢占机制正是为此存在。
所以本版场景的容量取"刚好容纳所有请求峰值"，把对比集中在
**同样跑完任务的前提下，两种分配器的显存利用效率差异**上。

由此得到的核心对比是：
  - 连续分配：块被预留但不填充 → 内部碎片大 → 利用率低
  - 分页分配：按需填充 → 内部碎片小 → 利用率高

抢占版本（以及"无抢占会死锁"的演示）留到下一版。
"""

from __future__ import annotations

from dataclasses import dataclass

from .core import (
    ContiguousAllocator,
    Engine,
    PagedAllocator,
    Request,
    Snapshot,
)


@dataclass
class Scenario:
    """一个工作负载的定义。"""

    name: str
    description: str = ""
    total_blocks: int = 48
    block_size: int = 16
    n_requests: int = 6
    prompt_len: int = 32
    max_len: int = 128
    arrival_interval: int = 2
    max_running: int = 32

    @property
    def total_capacity_tokens(self) -> int:
        return self.total_blocks * self.block_size

    @property
    def peak_demand_blocks(self) -> int:
        """所有请求同时达到 max_len 时需要的块数。"""
        per = (self.max_len + self.block_size - 1) // self.block_size
        return per * self.n_requests

    def make_requests(self) -> list[Request]:
        return [
            Request(
                req_id=i,
                arrival_step=i * self.arrival_interval,
                prompt_len=self.prompt_len,
                max_len=self.max_len,
            )
            for i in range(self.n_requests)
        ]


def run_one(scenario: Scenario, kind: str) -> list[Snapshot]:
    """用指定分配器跑一遍场景。"""
    if kind == "contiguous":
        alloc = ContiguousAllocator(scenario.total_blocks, scenario.block_size)
    elif kind == "paged":
        alloc = PagedAllocator(scenario.total_blocks, scenario.block_size)
    else:
        raise ValueError(f"未知分配器: {kind}")

    engine = Engine(alloc, max_running=scenario.max_running)
    return engine.run(scenario.make_requests())


def summarize(snaps: list[Snapshot], kind: str) -> dict:
    """从快照序列里提炼用于对比的指标。"""
    last = snaps[-1]
    final = {r.req_id: r for r in last.requests}
    n_finished = sum(1 for r in final.values() if r.state == "finished")
    n_rejected = sum(1 for r in final.values() if r.state == "rejected")

    peak_running = max(
        sum(1 for r in s.requests if r.state == "running") for s in snaps
    )
    peak_util = max(s.utilization for s in snaps)
    avg_util = sum(s.utilization for s in snaps) / len(snaps)
    # 平均"已占用容量比例"：连续分配因为要预留，这个值会明显更高
    avg_alloc_ratio = sum(s.allocated_ratio for s in snaps) / len(snaps)

    # 累计内部碎片（token·步）：浪费的"显存×时间"总量
    cum_frag = sum(s.internal_frag_tokens for s in snaps)
    # 累计已分配容量：衡量占了多少资源
    cum_alloc = sum(s.allocated_capacity_tokens for s in snaps)
    # 累计有效使用
    cum_used = sum(s.used_tokens for s in snaps)

    finishes = [r.finish_step for r in final.values() if r.finish_step is not None]
    makespan = max(finishes) if finishes else None

    return {
        "allocator": kind,
        "steps": len(snaps),
        "finished": n_finished,
        "rejected": n_rejected,
        "peak_concurrent": peak_running,
        "peak_utilization": peak_util,
        "avg_utilization": avg_util,
        "avg_alloc_ratio": avg_alloc_ratio,
        "cum_internal_frag": cum_frag,
        "cum_alloc": cum_alloc,
        "cum_used": cum_used,
        # 有效使用 / 已分配 = 块内填充率（1 - 内部碎片率）
        "fill_ratio": (cum_used / cum_alloc) if cum_alloc else 0.0,
        "makespan": makespan,
        "total_capacity_tokens": last.total_capacity_tokens,
    }


def compare(scenario: Scenario) -> tuple[list[Snapshot], list[Snapshot], dict]:
    a = run_one(scenario, "contiguous")
    b = run_one(scenario, "paged")
    return a, b, {
        "contiguous": summarize(a, "contiguous"),
        "paged": summarize(b, "paged"),
    }


def print_summary(summary: dict, scenario: Scenario) -> None:
    a = summary["contiguous"]
    b = summary["paged"]

    print("=" * 74)
    print(f"场景: {scenario.name}")
    if scenario.description:
        print(f"  {scenario.description}")
    print(f"  物理块 {scenario.total_blocks} × {scenario.block_size} token "
          f"= 容量 {scenario.total_capacity_tokens} token")
    print(f"  请求 {scenario.n_requests} 个：prompt {scenario.prompt_len} token，"
          f"max_len {scenario.max_len} token，每 {scenario.arrival_interval} 步到 1 个")
    print(f"  峰值需求 {scenario.peak_demand_blocks} 块 / 容量 "
          f"{scenario.total_blocks} 块"
          + ("  ✅ 能容纳" if scenario.peak_demand_blocks <= scenario.total_blocks
             else "  ❌ 超出（无抢占时会死锁）"))
    print("=" * 74)
    print(f"{'指标':<30}{'连续分配':>13}{'分页分配':>13}{'对比':>12}")
    print("-" * 74)

    def row(label, key, fmt="{:.0f}", kind="ratio"):
        va, vb = a[key], b[key]
        if va is None or vb is None:
            print(f"{label:<30}{'-':>13}{'-':>13}{'':>12}")
            return
        if kind == "ratio" and va:
            cmp_ = f"{vb / va:.2f}x"
        elif kind == "pp":
            cmp_ = f"{(vb - va) * 100:+.0f}pt"
        else:
            cmp_ = ""
        print(f"{label:<30}{fmt.format(va):>13}{fmt.format(vb):>13}{cmp_:>12}")

    row("完成的请求数", "finished")
    row("峰值并发", "peak_concurrent")
    row("平均占用容量比例", "avg_alloc_ratio", "{:.1%}", "pp")
    print("-" * 74)
    row("累计已分配容量(token·步)", "cum_alloc")
    row("累计有效使用(token·步)", "cum_used")
    row("累计内部碎片(token·步)", "cum_internal_frag")
    row("块内填充率", "fill_ratio", "{:.1%}", "pp")
    print("=" * 74)

    print("\n怎么读这张表：")
    print()
    print("  关键前提：两边处理的是【同一批请求】，所以'累计有效使用'必然相同。")
    print("  差别不在'干了多少活'，而在'为了干这些活占了多少显存'。")
    print()
    print("  · 平均占用容量比例 = 已分配的块容量 / 物理块池总容量")
    print("    连续分配在请求入场的那一刻就把 max_len 整段占住，")
    print("    所以全程占用率高——那些块即使空着，别人也用不了。")
    print()
    print("  · 块内填充率 = 有效使用 / 已分配容量 = 1 − 内部碎片率")
    print("    它直接回答'占住的块里有多少是真在用的'。")
    print()
    print("  · 累计内部碎片 = Σ(已分配容量 − 实际使用)")
    print("    可以理解为'持续浪费掉的显存×时间'，是资源浪费的累计量。")
