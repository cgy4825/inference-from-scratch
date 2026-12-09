"""预置场景。

设计原则
--------
1. **规模要小**——24 个块刚好两行网格，6 个请求能让三个队列都有内容，
   看的人不至于被淹没
2. **峰值需求 <= 容量**——本版还没有抢占，需求超容量会卡死
   （这正是下一个要做的功能）
3. **能看到"逐块增长"**——prompt 只占 1 块，max_len 需要 4 块，
   这样每一步都能看到 KVCacheManager 因为"需要新块"而去调 BlockPool
"""

from __future__ import annotations

from dataclasses import dataclass

from .core import Engine, Request


@dataclass
class Scenario:
    name: str
    description: str
    num_blocks: int = 24
    block_size: int = 16
    n_requests: int = 6
    prompt_len: int = 16
    max_len: int = 64
    arrival_interval: int = 2
    enable_preemption: bool = True
    alloc_mode: str = "paged"      # paged（vLLM）| contiguous（现有系统）
    target_ratio: float = 1.0      # target_len = max_len * ratio（<1 就有内部碎片）
    shared_prefix_len: int = 0     # 前多少个 token 在所有请求间相同（前缀共享）
    preempt_mode: str = "recompute"  # 抢占恢复方式：recompute | swap

    @property
    def total_capacity(self) -> int:
        return self.num_blocks * self.block_size

    @property
    def peak_demand_blocks(self) -> int:
        per = -(-self.max_len // self.block_size)
        return per * self.n_requests

    def make_requests(self) -> list[Request]:
        return [
            Request(
                req_id=i,
                arrival_step=i * self.arrival_interval,
                prompt_len=self.prompt_len,
                max_len=self.max_len,
                target_len=max(self.prompt_len,
                               int(self.max_len * self.target_ratio)),
                prefix_id=0,
                shared_prefix_len=self.shared_prefix_len,
            )
            for i in range(self.n_requests)
        ]


SCENARIOS: dict[str, Scenario] = {
    "basic": Scenario(
        name="basic",
        description="6 个请求，prompt 16 token（1 块）→ max_len 64 token（4 块）",
        num_blocks=24, block_size=16,
        n_requests=6, prompt_len=16, max_len=64,
        arrival_interval=2,
    ),
    "burst": Scenario(
        name="burst",
        description="6 个请求同时到达（间隔 0），观察 waiting 队列如何排队溢出",
        num_blocks=24, block_size=16,
        n_requests=6, prompt_len=16, max_len=64,
        arrival_interval=0,
    ),
    "longctx": Scenario(
        name="longctx",
        description="2 个请求但需要 max_len=192（12 块），观察大请求如何吃满块池",
        num_blocks=24, block_size=16,
        n_requests=2, prompt_len=16, max_len=192,
        arrival_interval=4,
    ),

    # ===== 抢占相关 =====
    "stress": Scenario(
        name="stress",
        description="峰值需求 32 块 > 容量 24 块。开启抢占 → 8 个全部完成；"
                    "关闭抢占 → 全部死锁。观察块不够时如何抢占最晚到达的请求",
        num_blocks=24, block_size=16,
        n_requests=8, prompt_len=16, max_len=64,
        arrival_interval=1,
        enable_preemption=True,
    ),
    "stress_nopreempt": Scenario(
        name="stress_nopreempt",
        description="同上场景但关闭抢占：所有请求卡死在原地，用来对比"
                    "「没有抢占会死锁」",
        num_blocks=24, block_size=16,
        n_requests=8, prompt_len=16, max_len=64,
        arrival_interval=1,
        enable_preemption=False,
    ),
    # ===== Fig 3 对比：连续分配 vs 分页分配 =====
    # 每个请求预留 64 token（4 块），但实际只生成到 32 token（2 块）
    "fig3_contiguous": Scenario(
        name="fig3_contiguous",
        description="现有系统：admit 时按 max_len 预留【连续】块。"
                    "预留 4 块但只用 2 块 → 内部碎片；凑不出连续段 → 外部碎片",
        num_blocks=24, block_size=16,
        n_requests=9, prompt_len=16, max_len=64,
        arrival_interval=2,
        alloc_mode="contiguous", target_ratio=0.5,
    ),
    "fig3_paged": Scenario(
        name="fig3_paged",
        description="vLLM：按实际需要逐块分配。同样容量能同时服务更多请求，"
                    "内部碎片只剩最后一个不满的块",
        num_blocks=24, block_size=16,
        n_requests=9, prompt_len=16, max_len=64,
        arrival_interval=2,
        alloc_mode="paged", target_ratio=0.5,
    ),

    # ===== 前缀共享（Fig 8）=====
    "prefix": Scenario(
        name="prefix",
        description="12 个请求共享同一段 32 token 前缀（2 个满块）。"
                    "前缀块被所有请求共用，ref_cnt 升到 12 —— 对应论文 Fig 8 "
                    "的 parallel sampling",
        num_blocks=24, block_size=16,
        n_requests=12, prompt_len=48, max_len=96,
        arrival_interval=1, shared_prefix_len=32,
        enable_preemption=True,
    ),
    "prefix_partial": Scenario(
        name="prefix_partial",
        description="共享前缀 40 token = 2.5 块，不是 block_size 的整数倍。"
                    "末尾那个部分块被共享 → 后续请求写它时必须 CoW 复制。"
                    "对比 prefix（32 token = 2 块整）能看到「命中更多 vs 需要复制」的取舍",
        num_blocks=24, block_size=16,
        n_requests=6, prompt_len=48, max_len=96,
        arrival_interval=1, shared_prefix_len=40,
        enable_preemption=True,
    ),
    "noprefix": Scenario(
        name="noprefix",
        description="同上场景但前缀不共享：每个请求自己占 3 块，"
                    "只能挤进 6 个并发",
        num_blocks=24, block_size=16,
        n_requests=12, prompt_len=48, max_len=96,
        arrival_interval=1, shared_prefix_len=0,
        enable_preemption=True,
    ),

    # ===== 抢占恢复方式对比（§7.3）=====
    "stress_swap": Scenario(
        name="stress_swap",
        description="与 stress 同场景，但抢占后用 swapping 恢复："
                    "保留已生成的 token，把 KV 块搬到 CPU，恢复时搬回来接着生成。"
                    "代价是搬运量（往返 2 倍）",
        num_blocks=24, block_size=16,
        n_requests=8, prompt_len=16, max_len=64,
        arrival_interval=1,
        enable_preemption=True, preempt_mode="swap",
    ),

    "heavy": Scenario(
        name="heavy",
        description="峰值需求 96 块 > 容量 24 块。抢占会很频繁，作废的 token "
                    "（重算代价）明显上升",
        num_blocks=24, block_size=16,
        n_requests=24, prompt_len=16, max_len=64,
        arrival_interval=0,
        enable_preemption=True,
    ),
}


def build(scenario: Scenario) -> tuple[Engine, list]:
    """跑一遍场景，返回 (engine, snapshots)。"""
    engine = Engine(
        num_blocks=scenario.num_blocks,
        block_size=scenario.block_size,
        max_steps=2000,
        enable_preemption=scenario.enable_preemption,
        alloc_mode=scenario.alloc_mode,
        preempt_mode=scenario.preempt_mode,
    )
    snaps = engine.run(scenario.make_requests())
    return engine, snaps


def print_trace(snaps: list, limit: int = 30) -> None:
    """在终端打印前若干步的数据流，便于快速检查。"""
    print("=" * 78)
    for s in snaps[:limit]:
        print(f"\n── step {s.step} " + "─" * 60)
        print(f"   waiting={[r['id'] for r in s.waiting]}  "
              f"running={[r['id'] for r in s.running]}  "
              f"finished={[r['id'] for r in s.finished]}")
        print(f"   空闲块={s.num_free}  已分配={s.allocated_blocks}  "
              f"内部碎片={s.internal_frag}  token={s.used_tokens}")
        for e in s.events:
            print(f"     [{e.kind:10s}] {e.text}")
    print("=" * 78)
