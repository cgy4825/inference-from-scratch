"""PagedAttention KV Cache 模拟器的核心。

模拟对象（四个组件，与 vLLM V1 的模块划分对应）
-----------------------------------------------
::

    Scheduler          调度器：waiting / running / finished 三个队列，
                       每轮决定接纳谁、谁生成 token

    KVCacheManager     KV Cache 管理器：为请求申请块、记录它占了多少块、
                       释放时归还；维护引用计数

    BlockPool          物理块池：一堆等大的 block，管理空闲块

    BlockTable         块表：每个请求一张「逻辑块序号 → 物理块号」的映射

一次请求的生命周期
------------------
::

    1) 到达        Scheduler.waiting.append(req)
    2) 被接纳      Scheduler.schedule() 选中 → KVCacheManager.allocate_slots(req, prompt_len)
                   → BlockPool.get_new_blocks(n) 返回物理块号
                   → BlockTable[req] = [b0, b1, ...]，每块 ref_cnt += 1
    3) 逐 token   每轮 decode：需要的块数增加时才再申请 1 块
    4) 完成        KVCacheManager.free(req) → BlockPool 收回 → BlockTable 删除

每一步都产生一组 ``Event``，记录"谁调用了谁、发生了什么"，
供可视化展示数据流。

设计约束
--------
本模块不导入任何绘图库，只输出 ``Snapshot`` / ``Event``。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ===========================================================================
# 基础数据结构
# ===========================================================================


class RequestState(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass
class Block:
    """一个物理块。"""

    block_id: int
    ref_cnt: int = 0        # 被多少个请求的 block table 指向（0 = 空闲）
    num_tokens: int = 0     # 块内已存了多少 token（<= block_size）

    @property
    def is_free(self) -> bool:
        return self.ref_cnt == 0

    def reset(self) -> None:
        self.ref_cnt = 0
        self.num_tokens = 0


@dataclass
class Request:
    """一个推理请求。"""

    req_id: int
    arrival_step: int
    prompt_len: int       # 输入 token 数
    max_len: int          # prompt + 最大输出 token 数

    state: RequestState = RequestState.WAITING
    num_generated: int = 0
    finish_step: int | None = None

    @property
    def num_tokens(self) -> int:
        return self.prompt_len + self.num_generated

    @property
    def is_done(self) -> bool:
        return self.num_tokens >= self.max_len


# ===========================================================================
# 事件：记录数据流
# ===========================================================================


@dataclass
class Event:
    """一步之内发生的一件事，用于在可视化里显示"数据流"。

    ``kind`` 的取值：
      - ``arrive``      请求到达，进入 waiting 队列
      - ``admit``       调度器接纳请求，KVCacheManager 成功分配到块
      - ``admit_fail``  KVCacheManager 分配失败，请求留在 waiting
      - ``generate``    该请求这一步生成了 1 个 token（可能顺带申请了新块）
      - ``grow``        生成时因为需要新块而调用了 get_new_blocks
      - ``grow_fail``   生成时需要新块但池里没有
      - ``finish``      请求完成，块被归还
      - ``idle``        没有请求在跑
    """

    kind: str
    req_id: int | None
    text: str                    # 人类可读的一句话
    data: dict[str, Any] = field(default_factory=dict)


# ===========================================================================
# BlockPool：物理块池
# ===========================================================================


class BlockPool:
    """物理块池。

    空闲块用「栈」管理（LIFO）。真实 vLLM 用双向链表做 LRU，
    但本版没有前缀复用，栈已经够用，而且更容易看懂。
    """

    def __init__(self, num_blocks: int, block_size: int) -> None:
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.blocks = [Block(i) for i in range(num_blocks)]
        # 空闲块栈：从尾部 pop 分配，push 归还
        self.free_stack: list[int] = list(range(num_blocks))

    # --- 分配 / 释放 ---

    def get_new_blocks(self, n: int) -> list[int] | None:
        """申请 n 个空闲块。不够就返回 None（不做部分分配）。"""
        if len(self.free_stack) < n:
            return None
        return [self.free_stack.pop() for _ in range(n)]

    def free_blocks(self, ids: list[int]) -> None:
        """归还块。"""
        for bid in ids:
            self.blocks[bid].reset()
            self.free_stack.append(bid)

    # --- 引用计数（为前缀共享预留，本版恒为 1）---

    def incref(self, ids: list[int]) -> None:
        for bid in ids:
            self.blocks[bid].ref_cnt += 1

    def decref(self, ids: list[int]) -> None:
        for bid in ids:
            self.blocks[bid].ref_cnt = max(0, self.blocks[bid].ref_cnt - 1)

    # --- 统计 ---

    @property
    def num_free(self) -> int:
        return len(self.free_stack)

    @property
    def largest_free_run(self) -> int:
        """最长连续空闲块数（按 block_id 连续）。这是外部碎片的度量。"""
        best = cur = 0
        for b in self.blocks:
            if b.is_free:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return best


# ===========================================================================
# BlockTable：逻辑块 → 物理块
# ===========================================================================


class BlockTable:
    """每个请求一张表：逻辑块序号 → 物理块号。

    这就是 PagedAttention 的核心——模型看到的逻辑块是连续的，
    实际物理块可以不连续，靠这张表翻译。
    """

    def __init__(self) -> None:
        self.tables: dict[int, list[int]] = {}

    def create(self, req_id: int) -> None:
        self.tables[req_id] = []

    def append(self, req_id: int, physical_id: int) -> None:
        self.tables.setdefault(req_id, []).append(physical_id)

    def get(self, req_id: int) -> list[int]:
        return self.tables.get(req_id, [])

    def num_blocks(self, req_id: int) -> int:
        return len(self.tables.get(req_id, []))

    def drop(self, req_id: int) -> None:
        self.tables.pop(req_id, None)


# ===========================================================================
# KVCacheManager：块分配与释放
# ===========================================================================


class KVCacheManager:
    """管理"请求需要多少块"与"池里有多少块"之间的关系。"""

    def __init__(self, pool: BlockPool) -> None:
        self.pool = pool
        self.table = BlockTable()
        self.block_size = pool.block_size

    def blocks_needed(self, num_tokens: int) -> int:
        return math.ceil(num_tokens / self.block_size)

    def allocate_slots(
        self, request: Request, target_tokens: int
    ) -> tuple[bool, list[int], list[Event]]:
        """确保请求有足够块容纳 ``target_tokens``。

        返回 (是否成功, 本次新申请的块号列表, 相关事件)。
        """
        events: list[Event] = []
        need = self.blocks_needed(target_tokens)
        have = self.table.num_blocks(request.req_id)

        new_ids: list[int] = []
        if need > have:
            ids = self.pool.get_new_blocks(need - have)
            if ids is None:
                events.append(Event(
                    kind="grow_fail" if have else "admit_fail",
                    req_id=request.req_id,
                    text=(f"KVCacheManager 需要 {need - have} 个新块，"
                          f"但 BlockPool 只剩 {self.pool.num_free} 个空闲块 → 分配失败"),
                    data={"need": need - have, "free": self.pool.num_free},
                ))
                return False, [], events

            self.pool.incref(ids)
            for bid in ids:
                self.table.append(request.req_id, bid)
            new_ids = ids
            events.append(Event(
                kind="grow" if have else "admit",
                req_id=request.req_id,
                text=(f"BlockPool.get_new_blocks({need - have}) → 物理块 {ids}；"
                      f"BlockTable[{request.req_id}] 现指向 "
                      f"{self.table.get(request.req_id)}"),
                data={"new_blocks": ids,
                      "table": list(self.table.get(request.req_id))},
            ))

        self._update_fill(request.req_id, target_tokens)
        return True, new_ids, events

    def _update_fill(self, req_id: int, target_tokens: int) -> None:
        """更新每块里已存了多少 token（前面的块满，最后一块可能不满）。"""
        for logical, bid in enumerate(self.table.get(req_id)):
            filled = min(self.block_size,
                         max(0, target_tokens - logical * self.block_size))
            self.pool.blocks[bid].num_tokens = filled

    def free(self, request: Request) -> list[Event]:
        """释放请求占用的全部块。"""
        ids = list(self.table.get(request.req_id))
        self.pool.decref(ids)
        # 引用计数归零的块才真正归还
        released = [b for b in ids if self.pool.blocks[b].ref_cnt == 0]
        self.pool.free_blocks(released)
        self.table.drop(request.req_id)
        return [Event(
            kind="finish",
            req_id=request.req_id,
            text=(f"KVCacheManager.free(req{request.req_id}) → 归还块 {ids}"
                  f"（其中 {len(released)} 个 ref_cnt 归零，回到空闲栈）"),
            data={"freed": ids, "released": released},
        )]

    # --- 统计 ---

    def used_tokens(self) -> int:
        return sum(b.num_tokens for b in self.pool.blocks)

    def allocated_blocks(self) -> int:
        return sum(1 for b in self.pool.blocks if not b.is_free)

    def internal_frag(self) -> int:
        """已分配的块里，空着没用的 token 槽位数。"""
        return self.allocated_blocks() * self.block_size - self.used_tokens()


# ===========================================================================
# Scheduler：三个队列
# ===========================================================================


class Scheduler:
    """FCFS 调度器（与论文 §4.5 一致）。

    队列语义：
      waiting  已到达但还没拿到空间的请求，按到达顺序（FCFS）
      running  正在生成
      finished 已完成
    """

    def __init__(self, max_running: int = 32) -> None:
        self.max_running = max_running
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: list[Request] = []


# ===========================================================================
# Engine：把四个组件串起来
# ===========================================================================


class Engine:
    """一步一轮的引擎。每一步做四件事，每一步产出一组 Event。"""

    def __init__(
        self,
        num_blocks: int = 24,
        block_size: int = 16,
        max_running: int = 32,
        max_steps: int = 200,
    ) -> None:
        self.pool = BlockPool(num_blocks, block_size)
        self.manager = KVCacheManager(self.pool)
        self.scheduler = Scheduler(max_running)
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.max_steps = max_steps

    # ------------------------------------------------------------------

    def run(self, requests: list[Request]) -> list[Snapshot]:
        pending = sorted(requests, key=lambda r: r.arrival_step)
        snapshots: list[Snapshot] = []

        for step in range(self.max_steps):
            events: list[Event] = []

            # --- 1. 到达 → 进 waiting ---
            for r in list(pending):
                if r.arrival_step <= step:
                    r.state = RequestState.WAITING
                    self.scheduler.waiting.append(r)
                    pending.remove(r)
                    events.append(Event(
                        kind="arrive", req_id=r.req_id,
                        text=(f"req{r.req_id} 到达 "
                              f"(prompt={r.prompt_len}, max_len={r.max_len}) "
                              f"→ Scheduler.waiting"),
                    ))

            # --- 2. FCFS 接纳：队头分不到空间就停（不跳过）---
            while (self.scheduler.waiting
                   and len(self.scheduler.running) < self.scheduler.max_running):
                r = self.scheduler.waiting[0]
                ok, _new, ev = self.manager.allocate_slots(r, r.prompt_len)
                if not ok:
                    events.extend(ev)
                    break          # FCFS：队头阻塞，后面的也不处理
                events.extend(ev)
                r.state = RequestState.RUNNING
                self.scheduler.waiting.pop(0)
                self.scheduler.running.append(r)
                events.append(Event(
                    kind="admit", req_id=r.req_id,
                    text=(f"Scheduler 接纳 req{r.req_id}："
                          f"waiting → running"),
                ))

            # --- 3. 每个 running 请求生成 1 token ---
            for r in list(self.scheduler.running):
                ok, new_ids, ev = self.manager.allocate_slots(
                    r, r.num_tokens + 1)
                if not ok:
                    events.extend(ev)
                    continue       # 本步这个请求生成失败
                events.extend(ev)
                r.num_generated += 1
                events.append(Event(
                    kind="generate", req_id=r.req_id,
                    text=(f"req{r.req_id} 生成第 {r.num_generated} 个 token"
                          f"（序列长度 {r.num_tokens}/{r.max_len}）"
                          + (f"，顺带申请新块 {new_ids}" if new_ids else "")),
                ))

            # --- 4. 完成检测 → 释放 ---
            for r in list(self.scheduler.running):
                if r.is_done:
                    r.state = RequestState.FINISHED
                    r.finish_step = step
                    events.extend(self.manager.free(r))
                    self.scheduler.running.remove(r)
                    self.scheduler.finished.append(r)

            if not events:
                events.append(Event(kind="idle", req_id=None,
                                    text="无请求在跑（空转）"))

            snapshots.append(self._snapshot(step, events))

            if not pending and not self.scheduler.running:
                break

        # 收尾：追加一帧静止画面，让"全部完成"这个阶段在动画里有内容
        if snapshots:
            snapshots.append(self._snapshot(
                snapshots[-1].step + 1,
                [Event(kind="idle", req_id=None,
                       text="所有请求已完成，物理块池恢复全空闲")],
            ))

        return snapshots

    # ------------------------------------------------------------------

    def _snapshot(self, step: int, events: list[Event]) -> Snapshot:
        pool = self.pool
        mgr = self.manager
        sch = self.scheduler

        total_cap = self.num_blocks * self.block_size
        used = mgr.used_tokens()
        alloc_blocks = mgr.allocated_blocks()

        return Snapshot(
            step=step,
            events=events,
            block_size=self.block_size,
            num_blocks=self.num_blocks,
            total_capacity=total_cap,
            # BlockPool 视角
            blocks=[
                {"id": b.block_id, "ref": b.ref_cnt, "tokens": b.num_tokens}
                for b in pool.blocks
            ],
            free_stack=list(reversed(pool.free_stack)),   # 栈顶在前，便于显示
            num_free=pool.num_free,
            largest_free_run=pool.largest_free_run,
            # BlockTable 视角
            tables={rid: list(ids) for rid, ids in mgr.table.tables.items()},
            # Scheduler 视角
            waiting=[
                {"id": r.req_id, "prompt": r.prompt_len, "max": r.max_len}
                for r in sch.waiting
            ],
            running=[
                {"id": r.req_id, "tokens": r.num_tokens, "max": r.max_len}
                for r in sch.running
            ],
            finished=[
                {"id": r.req_id, "finish": r.finish_step}
                for r in sch.finished
            ],
            # 指标
            used_tokens=used,
            allocated_blocks=alloc_blocks,
            allocated_capacity=alloc_blocks * self.block_size,
            internal_frag=mgr.internal_frag(),
            utilization=used / total_cap if total_cap else 0.0,
        )


# ===========================================================================
# 快照
# ===========================================================================


@dataclass
class Snapshot:
    """一步结束时的完整状态。"""

    step: int
    events: list[Event]

    block_size: int
    num_blocks: int
    total_capacity: int

    # BlockPool
    blocks: list[dict[str, Any]]
    free_stack: list[int]
    num_free: int
    largest_free_run: int

    # BlockTable
    tables: dict[int, list[int]]

    # Scheduler
    waiting: list[dict[str, Any]]
    running: list[dict[str, Any]]
    finished: list[dict[str, Any]]

    # 指标
    used_tokens: int
    allocated_blocks: int
    allocated_capacity: int
    internal_frag: int
    utilization: float
