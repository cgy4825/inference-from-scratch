"""把模拟器快照渲染成「与 vLLM 论文 Fig 6/7 同构」的可交互 HTML 页面。

为什么要同构
------------
看论文时 Fig 6（block table translation）和 Fig 7（两个请求同时存储）
是理解 PagedAttention 的关键图。把它们做成动画，
读论文时就能一眼对上"这个箭头对应代码里的哪一步"。

面板与论文图的对应关系
----------------------
::

    Fig 4  vLLM 系统总览      → 面板① 顶部的组件关系示意
    Fig 6  Block table 翻译   → 面板③ 逻辑块 ─↓─ 物理块（核心）
    Fig 7  两请求同时存储     → 面板③ 多个请求并列 + 共享物理块池
    Fig 5  分块注意力         → 面板③ 物理块上标 ref_cnt / 已填 token

    （Fig 3 的"三种浪费"需要连续分配对照组，留待后续加"对比模式"）

布局
----
::

    ┌──────────────────────────────────────────────────────────┐
    │ ① Scheduler（Fig 4 的 Scheduler 节点）                   │
    ├──────────────────────────────────────────────────────────┤
    │ ② 物理块池（Fig 7 底部的 physical blocks）               │
    ├──────────────────────────────────────────────────────────┤
    │ ③ Block Table Translation（Fig 6/7 的核心）              │
    │     req0   [L0]  [L1]  [L2]                              │
    │             ↓     ↓     ↓                                │
    │           [P23] [P22] [P21]                              │
    ├──────────────────────────────────────────────────────────┤
    │ ④ 本步数据流（哪个组件调用了哪个）                       │
    ├──────────────────────────────────────────────────────────┤
    │ ⑤ 指标                                                    │
    └──────────────────────────────────────────────────────────┘
"""

from __future__ import annotations

import json
from typing import Any

from ..sim.core import Snapshot


def _frame(snap: Snapshot) -> dict[str, Any]:
    owner: dict[int, int] = {}
    for req_id, ids in snap.tables.items():
        for b in ids:
            owner[b] = req_id

    return {
        "step": snap.step,
        "bs": snap.block_size,
        "nb": snap.num_blocks,
        "blocks": [
            {"id": b["id"], "ref": b["ref"], "tokens": b["tokens"],
             "owner": owner.get(b["id"])}
            for b in snap.blocks
        ],
        "free_stack": snap.free_stack,
        "num_free": snap.num_free,
        "largest_run": snap.largest_free_run,
        # 有序：running 在前，finished 在后，便于看当前的块表
        "tables": [
            {"id": rid, "ids": list(ids),
             "tokens": next((r["tokens"] for r in snap.running if r["id"] == rid), None),
             "max": next((r["max"] for r in snap.running if r["id"] == rid), None)}
            for rid, ids in snap.tables.items()
        ],
        "waiting": snap.waiting,
        "running": snap.running,
        "finished": snap.finished,
        "events": [
            {"kind": e.kind, "text": e.text} for e in snap.events
        ],
        "m": {
            "util": snap.utilization,
            "alloc": snap.allocated_blocks,
            "cap": snap.total_capacity,
            "used": snap.used_tokens,
            "frag": snap.internal_frag,
            "free": snap.num_free,
        },
    }


def build_frames(snaps: list[Snapshot]) -> list[dict[str, Any]]:
    return [_frame(s) for s in snaps]


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

_T = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  :root{
    --bg:#0e1217; --pnl:#151b22; --pnl2:#1a222b; --line:#27313c;
    --tx:#e0e7ef; --dim:#7d8b9a; --acc:#4da3ff;
    --g:#3ddc84; --r:#ff6b6b; --y:#ffc247; --p:#b78cff; --c:#4dd8d8;
  }
  *{box-sizing:border-box}
  body{margin:0;padding:13px 17px 24px;background:var(--bg);color:var(--tx);
       font-family:"DejaVu Sans","Segoe UI",system-ui,sans-serif;font-size:13px}
  h1{font-size:15.5px;margin:0 0 3px;font-weight:650}
  .sub{color:var(--dim);font-size:11.5px;margin-bottom:11px}

  /* 论文图号提示 */
  .figref{display:inline-block;padding:1px 6px;border-radius:4px;
          background:#1f2a36;color:var(--c);font-size:10.5px;font-weight:600;
          margin-left:6px;vertical-align:middle}

  /* 控制条 */
  .ctrl{display:flex;align-items:center;gap:8px;flex-wrap:wrap;
        background:var(--pnl);border:1px solid var(--line);border-radius:8px;
        padding:8px 12px;margin-bottom:11px}
  button{background:#212a35;color:var(--tx);border:1px solid var(--line);
         border-radius:6px;padding:5px 11px;cursor:pointer;font:inherit;
         font-size:12.5px;transition:.12s}
  button:hover{background:#2b3642;border-color:#3a4858}
  button:active{transform:translateY(1px)}
  button.pri{background:var(--acc);color:#04121f;border-color:var(--acc);
             font-weight:700;min-width:84px}
  button.pri:hover{background:#6cb5ff}
  input[type=range]{flex:1;min-width:130px;accent-color:var(--acc)}
  .step{font-variant-numeric:tabular-nums;color:var(--dim);min-width:72px;
        font-size:12px}
  select{background:#212a35;color:var(--tx);border:1px solid var(--line);
         border-radius:6px;padding:5px 6px;font:inherit;font-size:12.5px}

  .panel{background:var(--pnl);border:1px solid var(--line);border-radius:8px;
         padding:10px 12px 11px;margin-bottom:10px}
  .panel h2{font-size:12.5px;margin:0 0 7px;font-weight:650;
            display:flex;align-items:center;gap:6px}
  .num{display:inline-flex;align-items:center;justify-content:center;
       width:16px;height:16px;border-radius:4px;background:#2a3542;
       color:var(--acc);font-size:10px;font-weight:700}
  .note{color:var(--dim);font-size:10.5px;margin:-3px 0 7px}

  /* 架构示意（Fig 4 风格） */
  .arch{display:flex;align-items:center;gap:7px;flex-wrap:wrap;
        font-size:11px;color:var(--dim);margin-bottom:8px}
  .node{padding:3px 9px;border-radius:5px;background:#1d2733;
        border:1px solid #2c3947;color:#a8b8c8}
  .node.hl{background:#12314a;border-color:var(--acc);color:var(--acc)}
  .arrowc{color:#3d4c5c}

  /* 队列 */
  .queues{display:grid;grid-template-columns:repeat(3,1fr);gap:9px}
  .q{border-left:2px solid #2c3947;padding-left:8px}
  .qlab{font-size:10px;color:var(--dim);letter-spacing:.4px;margin-bottom:3px}
  .chips{display:flex;flex-wrap:wrap;gap:4px;min-height:20px}
  .chip{padding:1px 7px;border-radius:9px;font-size:11px;
        font-variant-numeric:tabular-nums}
  .chip.w{background:#2b2418;color:var(--y)}
  .chip.rn{background:#132a20;color:var(--g)}
  .chip.fn{background:#1a2530;color:var(--dim)}
  .none{color:#48535f;font-size:10.5px;font-style:italic}

  /* 物理块池 */
  .pool{display:grid;grid-template-columns:repeat(24,1fr);gap:3px}
  .pb{position:relative;height:32px;border-radius:3px;background:#0a0e13;
      border:1px solid #212a34;overflow:hidden}
  .pb .f{position:absolute;left:0;right:0;bottom:0}
  .pb .t{position:absolute;inset:0;display:flex;align-items:center;
         justify-content:center;font-size:8.5px;color:#8798aa;
         font-variant-numeric:tabular-nums}

  /* ===== 核心：Block Table 翻译（Fig 6 / Fig 7） ===== */
  .xr{display:flex;align-items:flex-start;gap:9px;margin-bottom:9px}
  .xr:last-child{margin-bottom:0}
  .xlab{width:52px;flex:none;font-size:11.5px;font-weight:600;
        font-variant-numeric:tabular-nums;padding-top:16px}
  .xbody{flex:1;min-width:0}
  .grid{display:grid;gap:4px;justify-content:start}
  .lb,.qb{height:24px;border-radius:4px;display:flex;align-items:center;
          justify-content:center;font-size:9.5px;font-variant-numeric:tabular-nums}
  .lb{background:#1e2a37;border:1px dashed #34465a;color:#96a8bb}
  .arw{height:14px;display:flex;align-items:center;justify-content:center;
       color:#3f5266;font-size:12px;line-height:1}
  .qb{position:relative;overflow:hidden;border:1px solid;font-weight:600}
  .qb .f{position:absolute;left:0;right:0;bottom:0}
  .qb .t{position:absolute;inset:0;display:flex;align-items:center;
         justify-content:center;font-size:9px;text-shadow:0 1px 2px #000b}
  .xempty{color:#48535f;font-size:11px;font-style:italic;padding:6px 0}

  /* 事件 */
  .ev{display:flex;gap:7px;font-size:11.5px;line-height:1.5;padding:1.5px 0}
  .ev .k{flex:none;width:66px;font-size:10px;font-weight:600;padding-top:1px}
  .ev .t{flex:1;color:#c5d1dd}
  .k-arrive{color:var(--y)} .k-admit{color:var(--g)}
  .k-grow{color:var(--p)} .k-generate{color:var(--acc)}
  .k-finish{color:var(--g)} .k-idle{color:#4d5865}
  .k-admit_fail,.k-grow_fail{color:var(--r)}

  /* 指标 */
  .metrics{display:grid;grid-template-columns:repeat(6,1fr);gap:8px;
           background:var(--pnl);border:1px solid var(--line);border-radius:8px;
           padding:9px 12px}
  .m{text-align:center}
  .m .v{font-size:16px;font-weight:700;font-variant-numeric:tabular-nums}
  .m .k{font-size:10px;color:var(--dim);margin-top:1px}
  .g{color:var(--g)} .r{color:var(--r)} .y{color:var(--y)} .a{color:var(--acc)}

  .legend{display:flex;gap:14px;flex-wrap:wrap;font-size:10.5px;
          color:var(--dim);margin-top:6px}
  .legend i{display:inline-block;width:11px;height:11px;border-radius:2px;
            margin-right:4px;vertical-align:-1px}
</style>
</head>
<body>

<h1>__TITLE__</h1>
<div class="sub">__SUBTITLE__</div>

<div class="ctrl">
  <button id="play" class="pri">▶ 播放</button>
  <button id="prev">◀</button>
  <button id="next">▶</button>
  <button id="reset">⟲</button>
  <input type="range" id="scrub" min="0" max="0" value="0" step="1">
  <span class="step" id="stepbox">0 / 0</span>
  <select id="speed">
    <option value="1500">0.5×</option>
    <option value="850" selected>1×</option>
    <option value="430">2×</option>
    <option value="200">4×</option>
  </select>
</div>

<!-- ① Scheduler -->
<div class="panel">
  <h2><span class="num">1</span>Scheduler
    <span class="figref">对应论文 Fig 4 的 Scheduler 节点</span></h2>
  <div class="arch">
    <span class="node hl">Scheduler</span>
    <span class="arrowc">──▶</span>
    <span class="node">KVCacheManager.allocate_slots()</span>
    <span class="arrowc">──▶</span>
    <span class="node">BlockPool.get_new_blocks()</span>
    <span class="arrowc">──▶</span>
    <span class="node">BlockTable 写入映射</span>
  </div>
  <div class="queues">
    <div class="q"><div class="qlab">WAITING（FCFS，队头阻塞）</div>
      <div class="chips" id="q-w"></div></div>
    <div class="q"><div class="qlab">RUNNING</div>
      <div class="chips" id="q-r"></div></div>
    <div class="q"><div class="qlab">FINISHED</div>
      <div class="chips" id="q-f"></div></div>
  </div>
</div>

<!-- ② 物理块池 -->
<div class="panel">
  <h2><span class="num">2</span>BlockPool · 物理块池
    <span class="figref">对应论文 Fig 7 底部的 physical blocks</span></h2>
  <div class="note">
    灰色 = 空闲 · 有颜色 = 被请求占用（同色同请求）· 填充高度 = 已存 token / block_size
    · 数字 = block_id
  </div>
  <div class="pool" id="pool"></div>
  <div class="legend">
    <span>空闲块 <b id="p-free"></b></span>
    <span>最长连续空闲 <b id="p-run"></b></span>
    <span>空闲栈顶 <b id="p-top"></b></span>
  </div>
</div>

<!-- ③ Block Table 翻译（核心） -->
<div class="panel">
  <h2><span class="num">3</span>Block Table Translation
    <span class="figref">对应论文 Fig 6（单请求）与 Fig 7（多请求）</span></h2>
  <div class="note">
    上排 = 逻辑块（请求视角，连续） · 箭头 = block table · 下排 = 物理块（实际位置，可不连续）
    · 物理块里的数字 = 已填 token / block_size
  </div>
  <div id="xtab"></div>
</div>

<!-- ④ 数据流 -->
<div class="panel">
  <h2><span class="num">4</span>本步数据流</h2>
  <div id="events"></div>
</div>

<!-- ⑤ 指标 -->
<div class="metrics">
  <div class="m"><div class="v a" id="m-util">0%</div><div class="k">显存利用率</div></div>
  <div class="m"><div class="v" id="m-alloc">0</div><div class="k">已分配块</div></div>
  <div class="m"><div class="v y" id="m-frag">0</div><div class="k">内部碎片(token)</div></div>
  <div class="m"><div class="v g" id="m-used">0</div><div class="k">已存 token</div></div>
  <div class="m"><div class="v" id="m-free">0</div><div class="k">空闲块</div></div>
  <div class="m"><div class="v" id="m-cap">0</div><div class="k">总容量(token)</div></div>
</div>

<script>
const DATA = __DATA__;
const PAL = ["#4da3ff","#ffb84d","#3ddc84","#ff6b6b","#b78cff","#4dd8d8",
             "#ff8cc8","#a3d94d","#ff9a4d","#6cb5ff","#c9d94d","#4dffb8"];
const col = id => id == null ? null : PAL[id % PAL.length];

let idx = 0, timer = null, playing = false;

function chips(el, arr, cls, fmt) {
  el.innerHTML = arr.length
    ? arr.map(x => `<span class="chip ${cls}">${fmt(x)}</span>`).join("")
    : `<span class="none">空</span>`;
}

function render() {
  const f = DATA.frames[idx];
  const bs = f.bs;

  /* --- Scheduler 三队列 --- */
  chips(document.getElementById("q-w"), f.waiting, "w", r => `req${r.id}`);
  chips(document.getElementById("q-r"), f.running, "rn", r => `req${r.id}`);
  chips(document.getElementById("q-f"), f.finished, "fn", r => `req${r.id}`);

  /* --- 物理块池 --- */
  document.getElementById("pool").innerHTML = f.blocks.map(b => {
    const c = col(b.owner);
    const ratio = b.ref ? b.tokens / bs : 0;
    const fill = c ? `height:${(ratio*100).toFixed(1)}%;background:${c};opacity:${0.32+0.68*ratio};` : "";
    const bd = c ? `border-color:${c}77;` : "";
    return `<div class="pb" style="${bd}" title="P${b.id} ref=${b.ref} tokens=${b.tokens}/${bs}">
      <div class="f" style="${fill}"></div><div class="t">${b.id}</div></div>`;
  }).join("");
  document.getElementById("p-free").textContent = f.num_free;
  document.getElementById("p-run").textContent = f.largest_run;
  document.getElementById("p-top").textContent = f.free_stack.length ? f.free_stack[0] : "-";

  /* --- Block Table 翻译（Fig 6 / Fig 7 风格） --- */
  const byId = {};
  f.blocks.forEach(b => byId[b.id] = b);

  const xtab = document.getElementById("xtab");
  if (!f.tables.length) {
    xtab.innerHTML = `<div class="xempty">暂无请求持有块</div>`;
  } else {
    xtab.innerHTML = f.tables.map(t => {
      const c = col(t.id);
      const n = t.ids.length;
      const cols = `grid-template-columns:repeat(${n}, 58px);`;
      const lg = t.ids.map((_, i) => `<div class="lb">L${i}</div>`).join("");
      const ar = t.ids.map(() => `<div class="arw">↓</div>`).join("");
      const pg = t.ids.map(pid => {
        const b = byId[pid] || {tokens:0, ref:0};
        const ratio = b.ref ? b.tokens / bs : 0;
        return `<div class="qb" style="border-color:${c}88;color:${c}">
          <div class="f" style="height:${(ratio*100).toFixed(1)}%;background:${c};opacity:.45"></div>
          <div class="t">P${pid}·${b.tokens}/${bs}</div>
        </div>`;
      }).join("");
      const tok = t.tokens != null ? ` ${t.tokens}/${t.max}` : "";
      return `<div class="xr">
        <div class="xlab" style="color:${c}">req${t.id}${tok}</div>
        <div class="xbody">
          <div class="grid" style="${cols}">${lg}</div>
          <div class="grid" style="${cols}">${ar}</div>
          <div class="grid" style="${cols}">${pg}</div>
        </div>
      </div>`;
    }).join("");
  }

  /* --- 数据流 --- */
  document.getElementById("events").innerHTML = f.events.map(e => {
    const lab = {arrive:"到达", admit:"接纳", admit_fail:"分配失败",
                 grow:"扩块", grow_fail:"扩块失败", generate:"生成",
                 finish:"完成", idle:"空转"}[e.kind] || e.kind;
    return `<div class="ev"><span class="k k-${e.kind}">${lab}</span>
      <span class="t">${e.text}</span></div>`;
  }).join("");

  /* --- 指标 --- */
  const m = f.m;
  document.getElementById("m-util").textContent = (m.util*100).toFixed(1) + "%";
  document.getElementById("m-alloc").textContent = m.alloc;
  document.getElementById("m-frag").textContent = m.frag;
  document.getElementById("m-used").textContent = m.used;
  document.getElementById("m-free").textContent = m.free;
  document.getElementById("m-cap").textContent = m.cap;

  document.getElementById("scrub").value = idx;
  document.getElementById("stepbox").textContent =
    `${idx} / ${DATA.frames.length - 1}`;
}

function setPlaying(v) {
  playing = v;
  const b = document.getElementById("play");
  b.textContent = v ? "⏸ 暂停" : "▶ 播放";
  b.classList.toggle("pri", !v);
  if (timer) { clearInterval(timer); timer = null; }
  if (v) timer = setInterval(() => {
    if (idx >= DATA.frames.length - 1) { setPlaying(false); return; }
    idx++; render();
  }, +document.getElementById("speed").value);
}

document.getElementById("play").onclick = () => setPlaying(!playing);
document.getElementById("prev").onclick = () => {
  setPlaying(false); if (idx > 0) { idx--; render(); } };
document.getElementById("next").onclick = () => {
  setPlaying(false); if (idx < DATA.frames.length - 1) { idx++; render(); } };
document.getElementById("reset").onclick = () => {
  setPlaying(false); idx = 0; render(); };
document.getElementById("scrub").oninput = e => {
  setPlaying(false); idx = +e.target.value; render(); };
document.getElementById("speed").onchange = () => {
  if (playing) { setPlaying(false); setPlaying(true); } };
document.addEventListener("keydown", e => {
  if (e.code === "Space") { e.preventDefault(); setPlaying(!playing); }
  else if (e.code === "ArrowLeft") {
    setPlaying(false); if (idx > 0) { idx--; render(); } }
  else if (e.code === "ArrowRight") {
    setPlaying(false); if (idx < DATA.frames.length - 1) { idx++; render(); } }
});

document.getElementById("scrub").max = DATA.frames.length - 1;
render();
</script>
</body>
</html>
"""


def write_player_html(frames, path: str, title: str = "", subtitle: str = "") -> str:
    import pathlib
    html = (_T.replace("__TITLE__", title)
              .replace("__SUBTITLE__", subtitle)
              .replace("__DATA__", json.dumps({"frames": frames}, ensure_ascii=False)))
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(html, encoding="utf-8")
    return str(p)
