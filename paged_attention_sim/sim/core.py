"""PagedAttention KV Cache 模拟器的核心。

设计原则
--------
本模块**不依赖任何绘图库**。它的唯一输出是「每一步的状态快照」，
供可视化层或统计脚本消费。

这样做的理由：
1. 核心逻辑可以用不变量测试（已分配 + 空闲 == 总数），不需要看图判断对错
2. 可视化方案可替换（GIF → HTML → 终端），不用改核心
3. 与真实系统一致：引擎产出 trace/metrics，UI 只消费

两个被对比的分配器
------------------
``ContiguousAllocator``（PagedAttention 之前）
    按 ``max_len`` 预留一段**连续**块。这同时产生两种浪费：
      - 内部碎片：预留了但请求实际没用到
      - 外部碎片：空闲块总数够，但凑不出连续的一段

``PagedAllocator``（vLLM 的做法）
    按需分配，每次只给"当前需要"的块，且**不要求连续**。
      - 内部碎片只剩最后一个不满的块
      - 外部碎片被消除（所有块等大，任何空闲块都能用）

两者对外暴露同一个接口，因此可以用同一个渲染器对比。

统计口径（三个层次，必须分清）
------------------------------
::

    total_capacity_tokens      物理块池总容量（常量）
    allocated_capacity_tokens  已被某个请求占用的块容量
    used_tokens                其中真正填了 K/V 的 token 数

    internal_frag_tokens = allocated_capacity - used_tokens
    free_blocks          = 完全空闲的块数
    largest_free_run     = 最长连续空闲块数（外部碎片的直接度量）
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol


# ---------------------------------------------------------------------------
# 数据结构
# ---------------------------------------------------------------------------


class RequestState(Enum):
    """请求的状态。"""

    WAITING = "waiting"      # 已到达，等待分配空间
    RUNNING = "running"      # 正在生成
    FINISHED = "finished"    # 已生成到 max_len
    REJECTED = "rejected"    # 一直分配不到空间


@dataclass
class Block:
    """一个物理块。

    两种分配器共用这个结构：``owner`` 是占用它的请求 id（None 表示空闲），
    ``num_used`` 是块内已填入的 token 数（0 到 block_size）。
    """

    block_id: int
    owner: int | None = None
    num_used: int = 0

    @property
    def is_free(self) -> bool:
        return self.owner is None

    def reset(self) -> None:
        self.owner = None
        self.num_used = 0


@dataclass
class Request:
    """一个推理请求。"""

    req_id: int
    arrival_step: int
    prompt_len: int      # 输入 token 数
    max_len: int         # prompt + 最大输出 token 数

    state: RequestState = RequestState.WAITING
    blocks: list[int] = field(default_factory=list)   # 逻辑块号 → 物理块号
    num_generated: int = 0
    finish_step: int | None = None

    @property
    def num_tokens(self) -> int:
        """当前序列长度（prompt + 已生成）。"""
        return self.prompt_len + self.num_generated

    @property
    def is_done(self) -> bool:
        return self.num_tokens >= self.max_len


# ---------------------------------------------------------------------------
# 快照（供可视化消费）
# ---------------------------------------------------------------------------


@dataclass
class BlockSnapshot:
    block_id: int
    owner: int | None
    num_used: int
    block_size: int


@dataclass
class RequestSnapshot:
    req_id: int
    state: str
    num_tokens: int
    max_len: int
    blocks: list[int]
    finish_step: int | None


@dataclass
class Snapshot:
    """一步的完整状态。"""

    step: int
    allocator_name: str
    block_size: int
    total_blocks: int
    blocks: list[BlockSnapshot]
    requests: list[RequestSnapshot]

    # 三个层次的容量
    total_capacity_tokens: int
    allocated_capacity_tokens: int
    used_tokens: int

    # 浪费与碎片
    internal_frag_tokens: int
    free_blocks: int
    largest_free_run: int

    # 派生指标
    utilization: float          # used / total_capacity
    allocated_ratio: float      # allocated_capacity / total_capacity


# ---------------------------------------------------------------------------
# 分配器接口
# ---------------------------------------------------------------------------


class Allocator(Protocol):
    """两种分配器的统一接口。"""

    name: str
    block_size: int
    total_blocks: int

    def try_admit(self, request: Request) -> bool: ...

    def grow(self, request: Request, target_tokens: int) -> bool: ...

    def release(self, request: Request) -> None: ...

    def snapshot_blocks(self) -> list[BlockSnapshot]: ...

    def free_blocks(self) -> int: ...

    def largest_free_run(self) -> int: ...


class _BlockStore:
    """物理块池的公共实现，两个分配器共享。"""

    def __init__(self, total_blocks: int, block_size: int) -> None:
        self.block_size = block_size
        self.total_blocks = total_blocks
        self.blocks = [Block(i) for i in range(total_blocks)]

    # --- 查询 ---

    def free_blocks(self) -> int:
        return sum(1 for b in self.blocks if b.is_free)

    def largest_free_run(self) -> int:
        """最长连续空闲块数。这是外部碎片的直接度量。"""
        best = cur = 0
        for b in self.blocks:
            if b.is_free:
                cur += 1
                best = max(best, cur)
            else:
                cur = 0
        return best

    def snapshot_blocks(self) -> list[BlockSnapshot]:
        return [
            BlockSnapshot(b.block_id, b.owner, b.num_used, self.block_size)
            for b in self.blocks
        ]

    # --- 分配原语 ---

    def _alloc_ids(self, ids: list[int], owner: int) -> None:
        for i in ids:
            self.blocks[i].owner = owner
            self.blocks[i].num_used = 0

    def _free_ids(self, ids: list[int]) -> None:
        for i in ids:
            self.blocks[i].reset()

    def _contiguous_run(self, need: int) -> list[int] | None:
        """找一段长度 >= need 的连续空闲块。找不到返回 None。"""
        run_start = None
        run_len = 0
        for b in self.blocks:
            if b.is_free:
                if run_start is None:
                    run_start = b.block_id
                run_len += 1
                if run_len >= need:
                    return list(range(run_start, run_start + need))
            else:
                run_start = None
                run_len = 0
        return None


# ---------------------------------------------------------------------------
# 连续分配器（PagedAttention 之前的做法）
# ---------------------------------------------------------------------------


class ContiguousAllocator(_BlockStore):
    """按 max_len 预留一段连续块。

    这是对照组的核心：它同时产生内部碎片和外部碎片。
    """

    name = "contiguous"

    def blocks_needed(self, max_len: int) -> int:
        return math.ceil(max_len / self.block_size)

    def try_admit(self, request: Request) -> bool:
        """一次性预留 max_len 所需的全部连续块，并写入 prompt。"""
        need = self.blocks_needed(request.max_len)

        # 关键差异 1：必须连续
        ids = self._contiguous_run(need)
        if ids is None:
            return False

        self._alloc_ids(ids, request.req_id)
        request.blocks = ids
        self._fill(request, request.prompt_len)
        return True

    def grow(self, request: Request, target_tokens: int) -> bool:
        """连续分配器不需要扩块——空间在 admit 时已预留好。

        只需要把新生成的 token 写进已预留的块里，永远不会失败。
        """
        self._fill(request, target_tokens)
        return True

    def _fill(self, request: Request, target_tokens: int) -> None:
        """按逻辑 token 位置更新每块的 num_used。"""
        target = min(target_tokens, request.max_len)
        for i, bid in enumerate(request.blocks):
            filled = min(self.block_size, max(0, target - i * self.block_size))
            self.blocks[bid].num_used = filled

    def release(self, request: Request) -> None:
        self._free_ids(request.blocks)
        request.blocks = []


# ---------------------------------------------------------------------------
# 分页分配器（vLLM 的做法）
# ---------------------------------------------------------------------------


class PagedAllocator(_BlockStore):
    """按需分配，不要求连续。"""

    name = "paged"

    def _take_free(self, n: int) -> list[int] | None:
        """取 n 个空闲块，不要求连续。"""
        ids: list[int] = []
        for b in self.blocks:
            if b.is_free:
                ids.append(b.block_id)
                if len(ids) == n:
                    return ids
        return None

    def try_admit(self, request: Request) -> bool:
        """只分配 prompt 所需的块。"""
        need = math.ceil(request.prompt_len / self.block_size)
        ids = self._take_free(need)
        if ids is None:
            return False
        self._alloc_ids(ids, request.req_id)
        request.blocks = list(ids)
        self._fill(request, request.prompt_len)
        return True

    def grow(self, request: Request, target_tokens: int) -> bool:
        """目标长度超出已分配容量时，再申请块（一次一块）。"""
        cap = len(request.blocks) * self.block_size
        while cap < target_tokens:
            ids = self._take_free(1)
            if ids is None:
                return False
            self._alloc_ids(ids, request.req_id)
            request.blocks.extend(ids)
            cap += self.block_size
        self._fill(request, target_tokens)
        return True

    def _fill(self, request: Request, target_tokens: int) -> None:
        """前面的块都满，只有最后一块可能不满。"""
        for i, bid in enumerate(request.blocks):
            filled = min(self.block_size, max(0, target_tokens - i * self.block_size))
            self.blocks[bid].num_used = filled

    def release(self, request: Request) -> None:
        self._free_ids(request.blocks)
        request.blocks = []


# ---------------------------------------------------------------------------
# 引擎
# ---------------------------------------------------------------------------


class Engine:
    """一步一轮的简化调度器（iteration-level）。

    每一步：
      1. 尝试接纳已到达的请求
      2. 每个 running 请求生成 1 个 token（需要时扩块）
      3. 完成的请求释放块
      4. 记录快照
    """

    def __init__(
        self,
        allocator: Allocator,
        max_running: int = 32,
        max_steps: int = 300,
    ) -> None:
        self.allocator = allocator
        self.max_running = max_running
        self.max_steps = max_steps

    def run(self, requests: list[Request]) -> list[Snapshot]:
        pending = sorted(requests, key=lambda r: r.arrival_step)
        running: list[Request] = []
        finished: list[Request] = []
        snapshots: list[Snapshot] = []

        for step in range(self.max_steps):
            # --- 1. 接纳新请求 ---
            for r in list(pending):
                if r.arrival_step > step:
                    continue
                if len(running) < self.max_running and self.allocator.try_admit(r):
                    r.state = RequestState.RUNNING
                    running.append(r)
                    pending.remove(r)

            # --- 2. 每个请求生成一个 token ---
            for r in list(running):
                r.num_generated += 1
                if not self.allocator.grow(r, r.num_tokens):
                    r.num_generated -= 1   # 扩不出块，这一步没成功

            # --- 3. 完成检测 ---
            for r in list(running):
                if r.is_done:
                    r.state = RequestState.FINISHED
                    r.finish_step = step
                    self.allocator.release(r)
                    running.remove(r)
                    finished.append(r)

            # --- 4. 快照 ---
            snapshots.append(self._snapshot(step, running + finished))

            if not pending and not running:
                break

        for r in pending:
            r.state = RequestState.REJECTED

        return snapshots

    def _snapshot(self, step: int, requests: list[Request]) -> Snapshot:
        blocks = self.allocator.snapshot_blocks()
        bs = self.allocator.block_size

        total_cap = self.allocator.total_blocks * bs
        allocated_blocks = sum(1 for b in blocks if b.owner is not None)
        allocated_cap = allocated_blocks * bs
        used = sum(b.num_used for b in blocks)

        return Snapshot(
            step=step,
            allocator_name=self.allocator.name,
            block_size=bs,
            total_blocks=self.allocator.total_blocks,
            blocks=blocks,
            requests=[
                RequestSnapshot(
                    req_id=r.req_id,
                    state=r.state.value,
                    num_tokens=r.num_tokens,
                    max_len=r.max_len,
                    blocks=list(r.blocks),
                    finish_step=r.finish_step,
                )
                for r in requests
            ],
            total_capacity_tokens=total_cap,
            allocated_capacity_tokens=allocated_cap,
            used_tokens=used,
            internal_frag_tokens=allocated_cap - used,
            free_blocks=self.allocator.free_blocks(),
            largest_free_run=self.allocator.largest_free_run(),
            utilization=used / total_cap if total_cap else 0.0,
            allocated_ratio=allocated_cap / total_cap if total_cap else 0.0,
        )
