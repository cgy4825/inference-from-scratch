"""把模拟器产出的快照序列渲染成一个可交互的 HTML 播放器。

为什么用 HTML 而不是 GIF
------------------------
1. **可控播放**：播放/暂停、单步前后、调速、拖动进度条
2. **零依赖**：单个自包含 HTML 文件，双击就能在浏览器打开
3. **可视化更强**：每个块可以画"填充水位"，内部碎片一眼可见
4. **可进仓库**：提交后能在 GitHub 上直接打开

用法
----
::

    from viz.player import build_frames, write_player_html
    frames = build_frames(snaps_a, snaps_b)
    write_player_html(frames, "out/demo.html", title="...")


视觉编码
--------
- 每个方块 = 一个物理块
- 方块的颜色 = 占用它的请求（同一请求同色）
- 方块内的填充高度 = ``num_used / block_size``
- **有颜色但填充很低的方块 = 内部碎片**（预留了但没用）
- 深灰空方块 = 完全空闲
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from ..sim.core import Snapshot


# ---------------------------------------------------------------------------
# 数据整理
# ---------------------------------------------------------------------------


def _panel(snap: Snapshot) -> dict[str, Any]:
    """把一份快照整理成前端需要的结构。"""
    return {
        "step": snap.step,
        "name": snap.allocator_name,
        "block_size": snap.block_size,
        "total_blocks": snap.total_blocks,
        "blocks": [
            {"id": b.block_id, "owner": b.owner, "used": b.num_used,
             "bs": b.block_size}
            for b in snap.blocks
        ],
        "requests": [
            {"id": r.req_id, "state": r.state, "tokens": r.num_tokens,
             "max_len": r.max_len, "blocks": r.blocks,
             "finish_step": r.finish_step}
            for r in snap.requests
        ],
        "stats": {
            "util": snap.utilization,
            "alloc_ratio": snap.allocated_ratio,
            "total_cap": snap.total_capacity_tokens,
            "alloc_cap": snap.allocated_capacity_tokens,
            "used": snap.used_tokens,
            "frag": snap.internal_frag_tokens,
            "free_blocks": snap.free_blocks,
            "largest_run": snap.largest_free_run,
        },
    }


def build_frames(
    snaps_a: list[Snapshot],
    snaps_b: list[Snapshot],
) -> list[dict[str, Any]]:
    """把两个分配器的快照序列对齐成一帧一帧的结构。

    两者的步数不同（分页分配通常更快结束），短的一方在末尾重复最后一帧，
    这样对比不会被"一边已经结束"打断。
    """
    n = max(len(snaps_a), len(snaps_b))
    frames: list[dict[str, Any]] = []
    for i in range(n):
        a = snaps_a[min(i, len(snaps_a) - 1)]
        b = snaps_b[min(i, len(snaps_b) - 1)]
        frames.append({"index": i, "a": _panel(a), "b": _panel(b)})
    return frames


# ---------------------------------------------------------------------------
# HTML 模板
# ---------------------------------------------------------------------------

_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  :root {
    --bg: #12161c;
    --panel: #1a2029;
    --line: #2b3440;
    --text: #d8dee9;
    --dim: #7b8794;
    --accent: #4da3ff;
    --good: #3ddc84;
    --bad: #ff6b6b;
    --warn: #ffc247;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 18px 22px 28px;
    background: var(--bg); color: var(--text);
    font-family: "DejaVu Sans", "Segoe UI", system-ui, sans-serif;
    font-size: 14px;
  }
  h1 { font-size: 17px; margin: 0 0 4px; font-weight: 600; }
  .sub { color: var(--dim); font-size: 12.5px; margin-bottom: 14px; }

  /* ---------- 控制条 ---------- */
  .controls {
    display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 8px; padding: 10px 14px; margin-bottom: 16px;
  }
  button {
    background: #232c38; color: var(--text); border: 1px solid var(--line);
    border-radius: 6px; padding: 6px 13px; cursor: pointer;
    font-size: 13.5px; font-family: inherit; transition: .12s;
  }
  button:hover { background: #2e3947; border-color: #3c4a5c; }
  button:active { transform: translateY(1px); }
  button.primary {
    background: var(--accent); color: #07121f; border-color: var(--accent);
    font-weight: 700; min-width: 92px;
  }
  button.primary:hover { background: #6cb5ff; }
  input[type=range] { flex: 1; min-width: 160px; accent-color: var(--accent); }
  .stepbox { font-variant-numeric: tabular-nums; color: var(--dim); min-width: 86px; }
  select {
    background: #232c38; color: var(--text); border: 1px solid var(--line);
    border-radius: 6px; padding: 6px 8px; font-family: inherit;
  }

  /* ---------- 双栏 ---------- */
  .grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 980px) { .grid2 { grid-template-columns: 1fr; } }

  .panel {
    background: var(--panel); border: 1px solid var(--line);
    border-radius: 8px; padding: 13px 15px 15px;
  }
  .panel h2 {
    font-size: 14.5px; margin: 0 0 3px; font-weight: 600;
    display: flex; align-items: center; gap: 8px;
  }
  .tag {
    font-size: 11px; padding: 2px 7px; border-radius: 4px;
    background: #26303c; color: var(--dim); font-weight: 500;
  }
  .panelnode { color: var(--dim); font-size: 12px; margin-bottom: 11px; }

  /* ---------- 物理块网格 ---------- */
  .blocks {
    display: grid; gap: 5px; margin-bottom: 13px;
    grid-template-columns: repeat(12, 1fr);
  }
  .blk {
    position: relative; height: 42px; border-radius: 4px;
    background: #0d1117; border: 1px solid #232c38;
    overflow: hidden;
  }
  .blk .fill {
    position: absolute; left: 0; right: 0; bottom: 0;
    transition: height .18s ease, background .18s ease;
  }
  .blk .lbl {
    position: absolute; inset: 0; display: flex;
    align-items: center; justify-content: center;
    font-size: 9.5px; color: #93a2b3; font-variant-numeric: tabular-nums;
    text-shadow: 0 1px 2px #000a;
  }

  /* ---------- 请求列表 ---------- */
  .reqs { display: flex; flex-direction: column; gap: 4px; }
  .req {
    display: flex; align-items: center; gap: 8px; font-size: 12.5px;
    padding: 3px 6px; border-radius: 4px; background: #161c24;
  }
  .req .dot { width: 10px; height: 10px; border-radius: 2px; flex: none; }
  .req .nm { width: 46px; color: var(--dim); font-variant-numeric: tabular-nums; }
  .req .bar {
    flex: 1; height: 9px; background: #0d1117; border-radius: 5px;
    overflow: hidden; position: relative;
  }
  .req .bar > i {
    position: absolute; inset: 0 auto 0 0; border-radius: 5px;
    transition: width .18s ease;
  }
  .req .meta { width: 108px; text-align: right; color: var(--dim);
               font-variant-numeric: tabular-nums; font-size: 11.5px; }
  .req.done { opacity: .5; }
  .req.done .meta { color: var(--good); }

  /* ---------- 统计 ---------- */
  .stats {
    display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px;
    margin-top: 12px; padding-top: 11px; border-top: 1px solid var(--line);
  }
  .stat { text-align: center; }
  .stat .v {
    font-size: 17px; font-weight: 700; font-variant-numeric: tabular-nums;
  }
  .stat .k { font-size: 10.5px; color: var(--dim); margin-top: 2px; }
  .g { color: var(--good); } .r { color: var(--bad); } .y { color: var(--warn); }

  .legend {
    display: flex; gap: 16px; flex-wrap: wrap; margin-top: 14px;
    color: var(--dim); font-size: 12px;
  }
  .legend span { display: flex; align-items: center; gap: 6px; }
  .sw { width: 13px; height: 13px; border-radius: 3px; display: inline-block; }
</style>
</head>
<body>

<h1>__TITLE__</h1>
<div class="sub">__SUBTITLE__</div>

<div class="controls">
  <button id="play" class="primary">▶ 播放</button>
  <button id="prev">◀ 上一步</button>
  <button id="next">下一步 ▶</button>
  <button id="reset">⟲ 回到开始</button>
  <input type="range" id="scrub" min="0" max="0" value="0" step="1">
  <span class="stepbox" id="stepbox">step 0 / 0</span>
  <select id="speed">
    <option value="1200">0.5×</option>
    <option value="700" selected>1×</option>
    <option value="380">2×</option>
    <option value="180">4×</option>
  </select>
</div>

<div class="grid2">
  <div class="panel" id="panel-a"></div>
  <div class="panel" id="panel-b"></div>
</div>

<div class="legend">
  <span><i class="sw" style="background:#3ddc84"></i> 块内填充 = 已用 token / block_size</span>
  <span><i class="sw" style="background:#ff6b6b"></i> 有颜色但填充低 = 内部碎片</span>
  <span><i class="sw" style="background:#0d1117;border:1px solid #232c38"></i> 完全空闲</span>
  <span id="frag-note"></span>
</div>

<script>
const DATA = __DATA__;

const PALETTE = [
  "#4da3ff", "#ffb84d", "#3ddc84", "#ff6b6b", "#b78cff",
  "#4dd8d8", "#ff8cc8", "#a3d94d", "#ff9a4d", "#6cb5ff",
  "#c9d94d", "#4dffb8", "#ff4d9a", "#9a4dff", "#4db8ff"
];
const colorOf = id => id == null ? null : PALETTE[id % PALETTE.length];

let idx = 0, timer = null, playing = false;

/* ---------- 渲染一个面板 ---------- */
function renderPanel(el, p, sideLabel) {
  const bs = p.block_size;
  const cells = p.blocks.map(b => {
    const col = colorOf(b.owner);
    const ratio = bs ? (b.used / bs) : 0;
    const fillStyle = col
      ? `height:${(ratio * 100).toFixed(1)}%;background:${col};opacity:${0.35 + 0.65 * ratio};`
      : "";
    const border = col ? `border-color:${col}55;` : "";
    return `<div class="blk" style="${border}" title="block ${b.id} · owner=${
      b.owner === null ? 'free' : 'req' + b.owner} · used=${b.used}/${bs}">
      <div class="fill" style="${fillStyle}"></div>
      <div class="lbl">${b.used || ''}</div>
    </div>`;
  }).join("");

  const reqs = p.requests.map(r => {
    const col = colorOf(r.id);
    const pct = Math.min(100, (r.tokens / r.max_len) * 100);
    const done = r.state === "finished";
    const stateTxt = done ? "完成"
                   : r.state === "running" ? "运行"
                   : r.state === "rejected" ? "拒绝" : "等待";
    return `<div class="req ${done ? 'done' : ''}">
      <span class="dot" style="background:${col}"></span>
      <span class="nm">req${r.id}</span>
      <span class="bar"><i style="width:${pct}%;background:${col}"></i></span>
      <span class="meta">${r.tokens}/${r.max_len} · ${stateTxt}</span>
    </div>`;
  }).join("");

  const s = p.stats;
  const utilPct = (s.util * 100).toFixed(1);
  const fragPct = s.alloc_cap ? (s.frag / s.alloc_cap * 100).toFixed(0) : "0";

  el.innerHTML = `
    <h2>${sideLabel} <span class="tag">${p.name}</span></h2>
    <div class="panelnode">${p.total_blocks} blocks × ${bs} tokens = ${
      s.total_cap} token 容量</div>
    <div class="blocks">${cells}</div>
    <div class="reqs">${reqs}</div>
    <div class="stats">
      <div class="stat"><div class="v g">${utilPct}%</div>
        <div class="k">有效利用率</div></div>
      <div class="stat"><div class="v y">${s.alloc_ratio < 0.001 ? 0 :
        (s.alloc_ratio * 100).toFixed(0)}%</div>
        <div class="k">已占用容量</div></div>
      <div class="stat"><div class="v r">${s.frag}</div>
        <div class="k">内部碎片 (token)</div></div>
      <div class="stat"><div class="v">${s.largest_run}</div>
        <div class="k">最长空闲连续块</div></div>
    </div>`;
  return fragPct;
}

/* ---------- 渲染一帧 ---------- */
function render() {
  const f = DATA.frames[idx];
  renderPanel(document.getElementById("panel-a"), f.a, "A · 连续分配");
  renderPanel(document.getElementById("panel-b"), f.b, "B · 分页分配");

  document.getElementById("scrub").value = idx;
  document.getElementById("stepbox").textContent =
    `step ${idx} / ${DATA.frames.length - 1}`;

  const a = f.a.stats, b = f.b.stats;
  const note = document.getElementById("frag-note");
  if (a.frag + b.frag > 0) {
    note.textContent = `内部碎片：连续 ${a.frag} vs 分页 ${b.frag} token`;
  } else {
    note.textContent = "";
  }
}

/* ---------- 播放控制 ---------- */
function setPlaying(v) {
  playing = v;
  const btn = document.getElementById("play");
  btn.textContent = v ? "⏸ 暂停" : "▶ 播放";
  btn.classList.toggle("primary", !v);
  if (timer) { clearInterval(timer); timer = null; }
  if (v) {
    const ms = +document.getElementById("speed").value;
    timer = setInterval(() => {
      if (idx >= DATA.frames.length - 1) { setPlaying(false); return; }
      idx++; render();
    }, ms);
  }
}

document.getElementById("play").onclick = () => setPlaying(!playing);

document.getElementById("prev").onclick = () => {
  setPlaying(false);
  if (idx > 0) { idx--; render(); }
};

document.getElementById("next").onclick = () => {
  setPlaying(false);
  if (idx < DATA.frames.length - 1) { idx++; render(); }
};

document.getElementById("reset").onclick = () => {
  setPlaying(false); idx = 0; render();
};

document.getElementById("scrub").oninput = e => {
  setPlaying(false); idx = +e.target.value; render();
};

document.getElementById("speed").onchange = () => {
  if (playing) { setPlaying(false); setPlaying(true); }
};

/* 键盘：空格播放/暂停，左右单步 */
document.addEventListener("keydown", e => {
  if (e.code === "Space") { e.preventDefault(); setPlaying(!playing); }
  else if (e.code === "ArrowLeft") { setPlaying(false); if (idx > 0) { idx--; render(); } }
  else if (e.code === "ArrowRight") {
    setPlaying(false);
    if (idx < DATA.frames.length - 1) { idx++; render(); }
  }
});

/* ---------- 启动 ---------- */
document.getElementById("scrub").max = DATA.frames.length - 1;
render();
</script>
</body>
</html>
"""


def write_player_html(
    frames: list[dict[str, Any]],
    path: str,
    title: str = "PagedAttention KV Cache Simulator",
    subtitle: str = "",
    autoplay: bool = False,
) -> str:
    """写出自包含的 HTML 播放器，返回文件路径。"""
    import pathlib

    data = {
        "frames": frames,
        "n": len(frames),
    }
    html = (
        _TEMPLATE
        .replace("__TITLE__", title)
        .replace("__SUBTITLE__", subtitle)
        .replace("__DATA__", json.dumps(data, ensure_ascii=False))
    )
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(html, encoding="utf-8")
    return str(p)
