"""PagedAttention KV Cache 模拟器的核心。

模拟对象（四个组件，与 vLLM V1 的模块划分对应）
-----------------------------------------------
::

    Scheduler          调度器：waiting / running / finished 三个队列，FCFS
    KVCacheManager     KV Cache 管理器：申请块、维护映射与引用计数、释放
    BlockPool          物理块池：等大的 block，管理空闲栈
    BlockTable         块表：逻辑块序号 → 物理块号

一次请求的生命周期
------------------
::

    1) 到达        Scheduler.waiting.append(req)
    2) 被接纳      Scheduler.schedule() 选中 → KVCacheManager.allocate_slots(req, prompt_len)
                   → BlockPool.get_new_blocks(n) 返回物理块号
                   → BlockTable[req] = [b0, b1, ...]，每块 ref_cnt += 1
    3) 逐 token   每轮 decode：需要的块数增加时才再申请 1 块
    4) 完成        KVCacheManager.free(req) → BlockPool 收回 → BlockTable 删除

抢占（§4.5）
-----------
块不够时，按 FCFS 抢占**最晚到达**的请求：

- **all-or-nothing**：整批释放它占的全部块
- **recomputation**：``num_generated`` 归零，恢复时重新 prefill（§7.3 说它通常比
  swapping 更优：开销不随块大小变化，最多只有 swapping 的 20%）
- **停止接纳新请求**：``preempted_pending`` 非空期间不再接纳新到达的请求，
  直到被抢占的序列全部完成。这是论文的防抖与防饥饿策略。

**防活锁的设计**：只抢占比自己**更晚到达**的请求。这样更早的请求一定有进展，
而最晚的请求会被反复抢占直到前面的完成——正是论文描述的行为。

本模块不导入任何绘图库，只输出 ``Snapshot`` / ``Event``。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ===========================================================================
# 基础结构
# ===========================================================================


class RequestState(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"
    PREEMPTED = "preempted"


@dataclass
class Block:
    """一个物理块。"""

    block_id: int
    ref_cnt: int = 0          # 被多少个请求的 block table 指向（0 = 空闲）
    num_tokens: int = 0       # 块内已存 token 数（<= block_size）

    @property
    def is_free(self) -> bool:
        return self.ref_cnt == 0

    def reset(self) -> None:
        self.ref_cnt = 0
        self.num_tokens = 0


@dataclass
class Request:
    req_id: int
    arrival_step: int
    prompt_len: int
    max_len: int                 # 【预留】长度：连续分配按它占空间
    target_len: int | None = None  # 【实际】会生成到哪；None 表示生成到 max_len
    # 前缀共享：prefix_id 相同的请求，前 shared_prefix_len 个 token 完全一致
    prefix_id: int = 0
    shared_prefix_len: int = 0

    state: RequestState = RequestState.WAITING
    num_generated: int = 0
    finish_step: int | None = None
    preempt_count: int = 0        # 被抢占次数
    lost_tokens: int = 0          # 因抢占而白算掉的 token 数（重算代价）
    swapped_tokens: int = 0       # 被换出到 CPU 的 token 数（搬运代价）
    recompute_tokens: int = 0     # 重新 prefill 的 token 数（prompt + 已生成）

    @property
    def num_tokens(self) -> int:
        return self.prompt_len + self.num_generated

    @property
    def effective_len(self) -> int:
        """实际会生成到的长度。max_len 与它的差额就是内部碎片。"""
        return self.target_len if self.target_len is not None else self.max_len

    @property
    def is_done(self) -> bool:
        return self.num_tokens >= self.effective_len


@dataclass
class Event:
    """一步之内发生的一件事。"""

    kind: str
    req_id: int | None
    text: str
    data: dict[str, Any] = field(default_factory=dict)


# ===========================================================================
# BlockPool
# ===========================================================================


class BlockPool:
    """物理块池。空闲块用栈管理（LIFO）。"""

    def __init__(self, num_blocks: int, block_size: int) -> None:
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_stack: list[int] = list(range(num_blocks))

    def get_new_blocks(self, n: int) -> list[int] | None:
        """按需取 n 个空闲块（不要求连续）—— 分页分配用。"""
        if len(self.free_stack) < n:
            return None
        return [self.free_stack.pop() for _ in range(n)]

    def get_contiguous_blocks(self, n: int) -> list[int] | None:
        """取 n 个【连续】空闲块 —— 连续分配用。

        这就是论文 Fig 3 里外部碎片的来源：即使空闲块总数够，
        也可能凑不出一段连续的长度。
        """
        run_start = None
        run_len = 0
        for b in self.blocks:
            if b.is_free:
                if run_start is None:
                    run_start = b.block_id
                run_len += 1
                if run_len >= n:
                    ids = list(range(run_start, run_start + n))
                    for i in ids:
                        self.free_stack.remove(i)
                    return ids
            else:
                run_start = None
                run_len = 0
        return None

    def free_blocks(self, ids: list[int]) -> None:
        for bid in ids:
            self.blocks[bid].reset()
            self.free_stack.append(bid)

    def incref(self, ids: list[int]) -> None:
        for bid in ids:
            self.blocks[bid].ref_cnt += 1

    def decref(self, ids: list[int]) -> None:
        for bid in ids:
            self.blocks[bid].ref_cnt = max(0, self.blocks[bid].ref_cnt - 1)

    @property
    def num_free(self) -> int:
        return len(self.free_stack)

    @property
    def largest_free_run(self) -> int:
        best = cur = 0
        for b in self.blocks:
            if b.is_free:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return best


# ===========================================================================
# BlockTable
# ===========================================================================


class BlockTable:
    """每请求一张表：逻辑块序号 → 物理块号。"""

    def __init__(self) -> None:
        self.tables: dict[int, list[int]] = {}

    def append(self, req_id: int, physical_id: int) -> None:
        self.tables.setdefault(req_id, []).append(physical_id)

    def get(self, req_id: int) -> list[int]:
        return self.tables.get(req_id, [])

    def num_blocks(self, req_id: int) -> int:
        return len(self.tables.get(req_id, []))

    def drop(self, req_id: int) -> None:
        self.tables.pop(req_id, None)


# ===========================================================================
# KVCacheManager
# ===========================================================================


class KVCacheManager:
    """管理"请求需要多少块"与"池里有多少块"。"""

    def __init__(self, pool: BlockPool, mode: str = "paged") -> None:
        self.pool = pool
        self.table = BlockTable()
        self.block_size = pool.block_size
        self.mode = mode          # "paged" | "contiguous"

        # 前缀共享：满块的缓存表
        self.cache: dict[tuple[int, int], int] = {}     # (prefix_id, 逻辑块号) → 物理块
        self.bid_to_key: dict[int, tuple[int, int]] = {}  # 反向索引，释放时用
        self.shared_hits = 0                            # 成功复用的块数
        self.cows = 0                                   # CoW 复制次数

    def blocks_needed(self, num_tokens: int) -> int:
        return math.ceil(num_tokens / self.block_size)

    def _share_prefix(self, request: Request) -> list[Event]:
        """为请求的前缀满块寻找可复用的物理块。

        只有【完全落在共享前缀内】的满块才参与共享——它们的内容不会再变，
        所以可以安全地让多个请求指向同一物理块，无需 CoW。
        """
        events: list[Event] = []
        # 覆盖到 ceil(...)：共享前缀末尾那个【未填满的块】也要共享，
        # 否则 parallel sampling 的分叉点之前无法完全复用。
        # 共享部分块 → 写入时必须 CoW（见 _update_fill）
        n_shared_blocks = -(-min(request.prompt_len,
                                 request.shared_prefix_len) // self.block_size)
        if n_shared_blocks <= 0:
            return events

        # 每块实际共享的 token 数：最后一块可能只共享了一部分
        shared_len = min(request.prompt_len, request.shared_prefix_len)

        reused: list[int] = []
        created: list[int] = []
        for i in range(n_shared_blocks):
            tokens_in_block = min(self.block_size,
                                  shared_len - i * self.block_size)
            key = (request.prefix_id, i)
            bid = self.cache.get(key)
            if bid is not None and self.pool.blocks[bid].ref_cnt > 0:
                # 命中：直接共享，ref_cnt += 1
                self.pool.incref([bid])
                self.table.append(request.req_id, bid)
                # 校正共享块的填充量：共享范围只到 shared_len 为止，
                # 超出部分属于各请求自己的内容，必须靠 CoW 分开
                self.pool.blocks[bid].num_tokens = tokens_in_block
                reused.append(bid)
                self.shared_hits += 1
            else:
                # 未命中：新建一个满块并登记
                got = self.pool.get_new_blocks(1)
                if got is None:
                    break
                bid = got[0]
                self.pool.incref([bid])
                self.table.append(request.req_id, bid)
                self.pool.blocks[bid].num_tokens = tokens_in_block
                self.cache[key] = bid
                self.bid_to_key[bid] = key
                created.append(bid)

        if reused:
            events.append(Event(
                kind="share", req_id=request.req_id,
                text=(f"前缀共享：req{request.req_id} 复用已有物理块 {reused}"
                      f"（ref_cnt 递增，不占新空间）"),
                data={"reused": reused},
            ))
        if created:
            events.append(Event(
                kind="grow", req_id=request.req_id,
                text=(f"前缀的 {len(created)} 个满块首次创建 {created}，"
                      f"登记进缓存供后续请求复用"),
                data={"new_blocks": created},
            ))
        return events

    def allocate_slots(
        self, request: Request, target_tokens: int
    ) -> tuple[bool, list[int], list[Event]]:
        """确保请求有足够块容纳 target_tokens。"""
        events: list[Event] = []
        have = self.table.num_blocks(request.req_id)

        if self.mode == "contiguous":
            # 连续分配：admit 时一次性预留 max_len 所需的【连续】块；
            # 之后不再申请新块（空间已留好），只更新填充情况。
            if have == 0:
                need = self.blocks_needed(request.max_len)
                ids = self.pool.get_contiguous_blocks(need)
                if ids is None:
                    events.append(Event(
                        kind="admit_fail", req_id=request.req_id,
                        text=(f"连续分配需要 {need} 个【连续】空闲块，但凑不出来"
                              f"（总空闲 {self.pool.num_free}，"
                              f"最长连续 {self.pool.largest_free_run}）"
                              f" → 外部碎片导致无法接纳"),
                        data={"need": need, "free": self.pool.num_free},
                    ))
                    return False, [], events
                self.pool.incref(ids)
                for bid in ids:
                    self.table.append(request.req_id, bid)
                events.append(Event(
                    kind="admit", req_id=request.req_id,
                    text=(f"连续分配：为 max_len={request.max_len} 预留 "
                          f"{need} 个连续块 {ids}（实际只会用到 "
                          f"{request.effective_len} token）"),
                    data={"new_blocks": ids},
                ))
            events.extend(self._update_fill(request.req_id, target_tokens))
            return True, [], events

        # ---- 分页分配（vLLM）----
        need = self.blocks_needed(target_tokens)
        new_ids: list[int] = []

        if have == 0 and request.shared_prefix_len > 0:
            events.extend(self._share_prefix(request))
            have = self.table.num_blocks(request.req_id)

        if need > have:
            ids = self.pool.get_new_blocks(need - have)
            if ids is None:
                events.append(Event(
                    kind="grow_fail" if have else "admit_fail",
                    req_id=request.req_id,
                    text=(f"KVCacheManager 需要 {need - have} 个新块，"
                          f"但 BlockPool 只剩 {self.pool.num_free} 个空闲块 → 失败"),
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
                      f"BlockTable[{request.req_id}] → {self.table.get(request.req_id)}"),
                data={"new_blocks": ids,
                      "table": list(self.table.get(request.req_id))},
            ))

        events.extend(self._update_fill(request.req_id, target_tokens))
        return True, new_ids, events

    def _update_fill(self, req_id: int, target_tokens: int) -> list[Event]:
        """更新每块的已存 token 数；写入前若块被共享则先 CoW。

        CoW 触发条件：这一块的填充量要变化，但 ref_cnt > 1（有别人在看）。
        """
        events: list[Event] = []
        for logical, bid in enumerate(self.table.get(req_id)):
            filled = min(self.block_size,
                         max(0, target_tokens - logical * self.block_size))
            blk = self.pool.blocks[bid]

            if filled != blk.num_tokens and blk.ref_cnt > 1:
                new_ids = self.pool.get_new_blocks(1)
                if new_ids is None:
                    events.append(Event(
                        kind="cow_fail", req_id=req_id,
                        text=f"需要 CoW 复制块 P{bid}，但 BlockPool 没有空闲块",
                    ))
                    return events
                nid = new_ids[0]
                self.pool.blocks[nid].num_tokens = blk.num_tokens
                self.pool.incref([nid])
                self.pool.decref([bid])
                self.table.get(req_id)[logical] = nid
                self.cows += 1
                events.append(Event(
                    kind="cow", req_id=req_id,
                    text=(f"CoW：req{req_id} 要写 L{logical}，但它与别人共享 "
                          f"P{bid}（ref_cnt={blk.ref_cnt}）→ 复制到 P{nid}，"
                          f"改指向新块"),
                    data={"from": bid, "to": nid},
                ))
                bid = nid
                blk = self.pool.blocks[nid]

            blk.num_tokens = filled
        return events

    def free(self, request: Request, kind: str = "finish",
             note: str = "完成") -> list[Event]:
        """释放请求占用的全部块。``kind`` 用于区分正常完成与抢占。"""
        ids = list(self.table.get(request.req_id))
        self.pool.decref(ids)
        released = [b for b in ids if self.pool.blocks[b].ref_cnt == 0]
        # 缓存失效：块真的被回收了，就不能再被后续请求复用
        for bid in released:
            key = self.bid_to_key.pop(bid, None)
            if key is not None and self.cache.get(key) == bid:
                del self.cache[key]
        self.pool.free_blocks(released)
        self.table.drop(request.req_id)
        return [Event(
            kind=kind,
            req_id=request.req_id,
            text=(f"{note}：KVCacheManager.free(req{request.req_id}) → 归还块 {ids}"
                  f"（{len(released)} 个 ref_cnt 归零，回到空闲栈）"),
            data={"freed": ids, "released": released},
        )]

    # --- 统计 ---

    def used_tokens(self) -> int:
        return sum(b.num_tokens for b in self.pool.blocks)

    def allocated_blocks(self) -> int:
        return sum(1 for b in self.pool.blocks if not b.is_free)

    def internal_frag(self) -> int:
        return self.allocated_blocks() * self.block_size - self.used_tokens()


# ===========================================================================
# Scheduler
# ===========================================================================


class Scheduler:
    """FCFS 调度器。"""

    def __init__(self, max_running: int = 32) -> None:
        self.max_running = max_running
        self.waiting: list[Request] = []
        self.running: list[Request] = []
        self.finished: list[Request] = []

    def sort_waiting(self) -> None:
        """保持 FCFS 顺序。"""
        self.waiting.sort(key=lambda r: (r.arrival_step, r.req_id))


# ===========================================================================
# Engine
# ===========================================================================


class Engine:
    def __init__(
        self,
        num_blocks: int = 24,
        block_size: int = 16,
        max_running: int = 32,
        max_steps: int = 300,
        enable_preemption: bool = True,
        alloc_mode: str = "paged",
        preempt_mode: str = "recompute",   # "recompute" | "swap"
    ) -> None:
        self.pool = BlockPool(num_blocks, block_size)
        self.manager = KVCacheManager(self.pool, mode=alloc_mode)
        self.alloc_mode = alloc_mode
        self.scheduler = Scheduler(max_running)
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.max_steps = max_steps
        self.enable_preemption = enable_preemption
        self.preempt_mode = preempt_mode
        self.total_swapped_tokens = 0     # 累计换出量（token，单向）
        self.total_recompute_tokens = 0   # 累计重新 prefill 量（token）

        # 抢占相关状态
        self.preemptions = 0
        self.preempted_pending: set[int] = set()

    # ------------------------------------------------------------------

    @staticmethod
    def _fcfs_key(r: Request) -> tuple[int, int]:
        """FCFS 顺序：先比到达时刻，再比 id（同一时刻到达时按提交顺序）。"""
        return (r.arrival_step, r.req_id)

    def _pick_victim(self, requester: Request) -> Request | None:
        """按 FCFS 选受害者：排在自己后面的（更晚到达 / 同刻但 id 更大）中最靠后那个。

        这条限制保证排在前面的请求一定有进展，不会出现 A 抢 B、B 抢 A 的活锁。
        """
        mine = self._fcfs_key(requester)
        candidates = [
            v for v in self.scheduler.running
            if v is not requester and self._fcfs_key(v) > mine
        ]
        if not candidates:
            return None
        return max(candidates, key=self._fcfs_key)

    def _do_preempt(self, victim: Request) -> list[Event]:
        """整批换出。恢复方式由 preempt_mode 决定。"""
        n_tokens = victim.num_tokens
        self.total_recompute_tokens += n_tokens if self.preempt_mode == "recompute" else 0
        n_blocks = len(self.manager.table.get(victim.req_id))

        if self.preempt_mode == "swap":
            # 保留进度，把块"搬到 CPU"
            events = self.manager.free(victim, kind="preempt",
                                       note="抢占换出到 CPU")
            victim.swapped_tokens += n_tokens
            self.total_swapped_tokens += n_tokens
            detail = (f"已生成的 {victim.num_generated} 个 token **保留**，"
                      f"{n_blocks} 块（{n_tokens} token 的 KV）换出到 CPU，"
                      f"恢复时搬回来接着生成")
            extra = {"swapped": n_tokens, "blocks": n_blocks}
        else:
            # 丢弃进度，恢复时重算
            lost = victim.num_generated
            # 真实工作量：恢复时要从 prompt 开始重新 prefill，
            # 即 prompt + 已生成 = n_tokens 个 token
            redo = n_tokens
            events = self.manager.free(victim, kind="preempt",
                                       note="抢占换出")
            victim.num_generated = 0
            victim.lost_tokens += lost
            victim.recompute_tokens += redo
            detail = (f"已生成的 {lost} 个 token **作废**，"
                      f"恢复时需重新 prefill {redo} 个 token"
                      f"（prompt {victim.prompt_len} + 已生成 {lost}）")
            extra = {"lost": lost, "redo": redo}

        victim.preempt_count += 1
        victim.state = RequestState.PREEMPTED
        self.scheduler.running.remove(victim)
        self.scheduler.waiting.append(victim)
        self.scheduler.sort_waiting()
        self.preemptions += 1
        self.preempted_pending.add(victim.req_id)

        events.append(Event(
            kind="preempt", req_id=victim.req_id,
            text=(f"Scheduler 抢占 req{victim.req_id}（最晚到达，FCFS）："
                  f"running → waiting；{detail}"),
            data=extra,
        ))
        return events

    # ------------------------------------------------------------------

    def run(self, requests: list[Request]) -> list[Snapshot]:
        pending = sorted(requests, key=lambda r: (r.arrival_step, r.req_id))
        snapshots: list[Snapshot] = []

        for step in range(self.max_steps):
            events: list[Event] = []

            # --- 1. 到达 ---
            for r in list(pending):
                if r.arrival_step <= step:
                    r.state = RequestState.WAITING
                    self.scheduler.waiting.append(r)
                    pending.remove(r)
                    events.append(Event(
                        kind="arrive", req_id=r.req_id,
                        text=(f"req{r.req_id} 到达 (prompt={r.prompt_len}, "
                              f"max_len={r.max_len}) → Scheduler.waiting"),
                    ))
            if self.scheduler.waiting:
                self.scheduler.sort_waiting()

            # --- 2. 接纳（draining 期间不接纳新请求，论文 §4.5）---
            draining = bool(self.preempted_pending)
            if draining and self.scheduler.waiting:
                events.append(Event(
                    kind="hold", req_id=None,
                    text=(f"存在被抢占未完成的请求 "
                          f"{sorted(self.preempted_pending)} → 暂停接纳新请求"),
                ))
            # draining 期间：只挡【新到达】的请求，被抢占的必须允许恢复，
            # 否则它们永远回不来（论文的原意是"暂停接纳新请求"，不是"冻结所有人"）
            if True:
                while (self.scheduler.waiting
                       and len(self.scheduler.running) < self.scheduler.max_running):
                    r = self.scheduler.waiting[0]
                    if draining and r.req_id not in self.preempted_pending:
                        break          # 队头是新请求，暂停接纳
                    # 用 num_tokens 而不是 prompt_len：
                    # swap 恢复的请求已经生成过一些 token，需要按当前长度恢复块
                    ok, _new, ev = self.manager.allocate_slots(r, r.num_tokens)
                    events.extend(ev)
                    if not ok:
                        break            # FCFS：队头阻塞
                    r.state = RequestState.RUNNING
                    self.scheduler.waiting.pop(0)
                    self.scheduler.running.append(r)
                    events.append(Event(
                        kind="admit", req_id=r.req_id,
                        text=f"Scheduler 接纳 req{r.req_id}：waiting → running",
                    ))

            # --- 3. 每个 running 请求生成 1 token ---
            for r in list(self.scheduler.running):
                ok, new_ids, ev = self.manager.allocate_slots(r, r.num_tokens + 1)
                events.extend(ev)

                if not ok and self.enable_preemption:
                    victim = self._pick_victim(r)
                    if victim is not None:
                        events.extend(self._do_preempt(victim))
                        # 腾出空间后重试
                        ok, new_ids, ev2 = self.manager.allocate_slots(
                            r, r.num_tokens + 1)
                        events.extend(ev2)

                if not ok:
                    continue

                r.num_generated += 1
                events.append(Event(
                    kind="generate", req_id=r.req_id,
                    text=(f"req{r.req_id} 生成第 {r.num_generated} 个 token"
                          f"（{r.num_tokens}/{r.max_len}）"
                          + (f"，顺带申请新块 {new_ids}" if new_ids else "")),
                ))

            # --- 4. 完成 ---
            for r in list(self.scheduler.running):
                if r.is_done:
                    r.state = RequestState.FINISHED
                    r.finish_step = step
                    events.extend(self.manager.free(r))
                    self.scheduler.running.remove(r)
                    self.scheduler.finished.append(r)
                    self.preempted_pending.discard(r.req_id)

            if not events:
                events.append(Event(kind="idle", req_id=None, text="无请求在跑（空转）"))

            snapshots.append(self._snapshot(step, events))

            # waiting 非空时不能结束：可能是 draining 挡住了，或暂时没空间
            if (not pending and not self.scheduler.running
                    and not self.scheduler.waiting):
                break

        # 收尾帧：让"全部完成"阶段在动画里有内容
        if snapshots:
            snapshots.append(self._snapshot(
                snapshots[-1].step + 1,
                [Event(kind="idle", req_id=None,
                       text="所有请求已完成，物理块池恢复全空闲")],
            ))
        return snapshots

    # ------------------------------------------------------------------

    def _snapshot(self, step: int, events: list[Event]) -> Snapshot:
        pool, mgr, sch = self.pool, self.manager, self.scheduler
        total_cap = self.num_blocks * self.block_size
        used = mgr.used_tokens()
        alloc_blocks = mgr.allocated_blocks()

        return Snapshot(
            step=step,
            events=events,
            block_size=self.block_size,
            num_blocks=self.num_blocks,
            total_capacity=total_cap,
            blocks=[{"id": b.block_id, "ref": b.ref_cnt, "tokens": b.num_tokens}
                    for b in pool.blocks],
            free_stack=list(reversed(pool.free_stack)),
            num_free=pool.num_free,
            largest_free_run=pool.largest_free_run,
            tables={rid: list(ids) for rid, ids in mgr.table.tables.items()},
            waiting=[{"id": r.req_id, "prompt": r.prompt_len, "max": r.max_len}
                     for r in sch.waiting],
            running=[{"id": r.req_id, "tokens": r.num_tokens, "max": r.max_len,
                      "target": r.effective_len}
                     for r in sch.running],
            finished=[{"id": r.req_id, "finish": r.finish_step,
                       "preempted": r.preempt_count}
                      for r in sch.finished],
            used_tokens=used,
            allocated_blocks=alloc_blocks,
            allocated_capacity=alloc_blocks * self.block_size,
            internal_frag=mgr.internal_frag(),
            utilization=used / total_cap if total_cap else 0.0,
            preemptions=self.preemptions,
            preempted_pending=sorted(self.preempted_pending),
            preempt_enabled=self.enable_preemption,
            alloc_mode=self.alloc_mode,
            shared_hits=self.manager.shared_hits,
            cows=self.manager.cows,
            cached_blocks=len(self.manager.cache),
            preempt_mode=self.preempt_mode,
            total_swapped_tokens=self.total_swapped_tokens,
            total_lost_tokens=sum(r.lost_tokens for r in sch.finished)
            + sum(r.lost_tokens for r in sch.running)
            + sum(r.lost_tokens for r in sch.waiting),
            total_recompute_tokens=self.total_recompute_tokens,
        )


@dataclass
class Snapshot:
    step: int
    events: list[Event]
    block_size: int
    num_blocks: int
    total_capacity: int
    blocks: list[dict[str, Any]]
    free_stack: list[int]
    num_free: int
    largest_free_run: int
    tables: dict[int, list[int]]
    waiting: list[dict[str, Any]]
    running: list[dict[str, Any]]
    finished: list[dict[str, Any]]
    used_tokens: int
    allocated_blocks: int
    allocated_capacity: int
    internal_frag: int
    utilization: float
    preemptions: int = 0
    preempted_pending: list[int] = field(default_factory=list)
    preempt_enabled: bool = True
    alloc_mode: str = "paged"
    shared_hits: int = 0
    cached_blocks: int = 0
    cows: int = 0
    preempt_mode: str = "recompute"
    total_swapped_tokens: int = 0
    total_lost_tokens: int = 0
    total_recompute_tokens: int = 0
