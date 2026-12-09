"""把模拟器的快照序列渲染成一个「系统仪表盘」式的可交互 HTML 页面。

面板布局
--------
::

    ┌────────────────────────┬──────────────────────────────────┐
    │ ① Scheduler            │ ③ BlockPool（物理块网格）        │
    │   waiting/running/     │   ref_cnt + 填充水位             │
    │   finished 三个队列    │                                  │
    ├────────────────────────┼──────────────────────────────────┤
    │ ② KVCacheManager       │ ④ BlockTable                     │
    │   每个请求占几块/需几块│   逻辑块 → 物理块映射            │
    ├────────────────────────┴──────────────────────────────────┤
    │ ⑤ 本步数据流（事件日志，逐步显示调用链）                  │
    ├───────────────────────────────────────────────────────────┤
    │ ⑥ 指标：利用率 / 已分配 / 内部碎片 / 空闲块               │
    └───────────────────────────────────────────────────────────┘

每一帧显示"这一步四个组件各自的状态"以及"这一步发生了什么"，
配合播放控制就能看清一次请求从到达到完成的完整过程。
"""

from __future__ import annotations

import json
from typing import Any

from ..sim.core import Snapshot


def _frame(snap: Snapshot) -> dict[str, Any]:
    """把一份 Snapshot 转成前端可直接用的结构。"""
    # 物理块 → 占用它的请求（从 block table 反推，用于上色）
    owner: dict[int, int] = {}
    for req_id, ids in snap.tables.items():
        for b in ids:
            owner[b] = req_id

    return {
        "step": snap.step,
        "bs": snap.block_size,
        "nb": snap.num_blocks,
        "blocks": [
            {
                "id": b["id"],
                "ref": b["ref"],
                "tokens": b["tokens"],
                "owner": owner.get(b["id"]),
            }
            for b in snap.blocks
        ],
        "free_stack": snap.free_stack,
        "num_free": snap.num_free,
        "largest_run": snap.largest_free_run,
        "tables": {str(k): v for k, v in snap.tables.items()},
        "waiting": snap.waiting,
        "running": snap.running,
        "finished": snap.finished,
        "events": [
            {"kind": e.kind, "req": e.req_id, "text": e.text}
            for e in snap.events
        ],
        "metrics": {
            "util": snap.utilization,
            "alloc_blocks": snap.allocated_blocks,
            "alloc_cap": snap.allocated_capacity,
            "used": snap.used_tokens,
            "frag": snap.internal_frag,
            "free": snap.num_free,
            "total_cap": snap.total_capacity,
        },
    }


def build_frames(snaps: list[Snapshot]) -> list[dict[str, Any]]:
    return [_frame(s) for s in snaps]


# ---------------------------------------------------------------------------
# HTML 模板
# ---------------------------------------------------------------------------

_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>__TITLE__</title>
<style>
  :root{
    --bg:#0f1318; --panel:#161c23; --panel2:#1b232c; --line:#28323d;
    --text:#dfe6ee; --dim:#7f8d9c; --accent:#4da3ff;
    --green:#3ddc84; --red:#ff6b6b; --yellow:#ffc247; --purple:#b78cff;
  }
  *{box-sizing:border-box}
  body{margin:0;padding:14px 18px 26px;background:var(--bg);color:var(--text);
       font-family:"DejaVu Sans","Segoe UI",system-ui,sans-serif;font-size:13.5px}
  h1{font-size:16px;margin:0 0 3px;font-weight:650}
  .sub{color:var(--dim);font-size:12px;margin-bottom:12px}

  /* 控制条 */
  .ctrl{display:flex;align-items:center;gap:9px;flex-wrap:wrap;
        background:var(--panel);border:1px solid var(--line);border-radius:8px;
        padding:9px 13px;margin-bottom:13px}
  button{background:#222b36;color:var(--text);border:1px solid var(--line);
         border-radius:6px;padding:5px 12px;cursor:pointer;font:inherit;font-size:13px;
         transition:.12s}
  button:hover{background:#2c3743;border-color:#3b4a5a}
  button:active{transform:translateY(1px)}
  button.pri{background:var(--accent);color:#04121f;border-color:var(--accent);
             font-weight:700;min-width:86px}
  button.pri:hover{background:#6cb5ff}
  input[type=range]{flex:1;min-width:140px;accent-color:var(--accent)}
  .step{font-variant-numeric:tabular-nums;color:var(--dim);min-width:78px}
  select{background:#222b36;color:var(--text);border:1px solid var(--line);
         border-radius:6px;padding:5px 7px;font:inherit;font-size:13px}

  /* 四宫格 */
  .grid{display:grid;grid-template-columns:minmax(260px,32%) 1fr;
        gap:12px;margin-bottom:12px}
  .panel{background:var(--panel);border:1px solid var(--line);border-radius:8px;
         padding:11px 13px 12px}
  .panel h2{font-size:12.5px;margin:0 0 8px;font-weight:650;color:var(--text);
            display:flex;align-items:center;gap:7px}
  .num{display:inline-flex;align-items:center;justify-content:center;
       width:17px;height:17px;border-radius:4px;background:#2b3642;
       color:var(--accent);font-size:10.5px;font-weight:700}
  .note{color:var(--dim);font-size:11px;margin:-4px 0 8px}

  /* 队列 */
  .queue{margin-bottom:9px}
  .qlab{font-size:11px;color:var(--dim);margin-bottom:4px;letter-spacing:.3px}
  .chips{display:flex;flex-wrap:wrap;gap:5px;min-height:23px}
  .chip{padding:2px 8px;border-radius:11px;font-size:11.5px;
        font-variant-numeric:tabular-nums;border:1px solid transparent}
  .chip.wait{background:#2a2418;color:var(--yellow);border-color:#4a3f1e}
  .chip.run{background:#132a20;color:var(--green);border-color:#1e4a36}
  .chip.fin{background:#1b2632;color:var(--dim);border-color:#2a3a4a}
  .empty{color:#4a5663;font-size:11px;font-style:italic}

  /* 物理块网格 */
  .blocks{display:grid;grid-template-columns:repeat(12,1fr);gap:4px}
  .blk{position:relative;height:38px;border-radius:4px;background:#0a0e13;
       border:1px solid #222b36;overflow:hidden}
  .blk .fill{position:absolute;left:0;right:0;bottom:0;transition:.18s}
  .blk .txt{position:absolute;inset:0;display:flex;flex-direction:column;
            align-items:center;justify-content:center;line-height:1.05;
            font-size:9px;color:#8fa0b2;font-variant-numeric:tabular-nums;
            text-shadow:0 1px 2px #000b}
  .blk .txt b{font-size:9.5px;color:#c3cfdb}
  .poolfoot{display:flex;gap:14px;margin-top:8px;font-size:11.5px;color:var(--dim)}
  .poolfoot b{color:var(--text);font-variant-numeric:tabular-nums}

  /* 请求表 */
  .reqrow{display:flex;align-items:center;gap:7px;font-size:12px;
          padding:3px 5px;border-radius:4px;margin-bottom:3px;background:#121821}
  .dot{width:9px;height:9px;border-radius:2px;flex:none}
  .rid{width:44px;color:var(--dim);font-variant-numeric:tabular-nums}
  .blklist{flex:1;font-family:inherit;color:#a9b8c8;font-variant-numeric:tabular-nums;
           font-size:11.5px;overflow:hidden;white-space:nowrap;text-overflow:ellipsis}
  .cnt{color:var(--dim);font-variant-numeric:tabular-nums;font-size:11px;width:62px;
       text-align:right}

  /* 事件日志 */
  .log{background:var(--panel);border:1px solid var(--line);border-radius:8px;
       padding:10px 13px 12px;margin-bottom:12px}
  .log h2{font-size:12.5px;margin:0 0 8px;font-weight:650}
  .ev{display:flex;gap:8px;font-size:12px;line-height:1.5;padding:2px 0;
      border-bottom:1px solid #1d242d}
  .ev:last-child{border-bottom:none}
  .ev .k{flex:none;width:84px;font-size:11px;font-weight:600;
         font-variant-numeric:tabular-nums}
  .ev .t{flex:1;color:#c8d3de;word-break:break-word}
  .k-arrive{color:var(--yellow)} .k-admit{color:var(--green)}
  .k-grow{color:var(--purple)} .k-generate{color:var(--accent)}
  .k-finish{color:var(--green)} .k-idle{color:#556}
  .k-admit_fail,.k-grow_fail{color:var(--red)}

  /* 指标 */
  .metrics{display:grid;grid-template-columns:repeat(5,1fr);gap:10px;
           background:var(--panel);border:1px solid var(--line);border-radius:8px;
           padding:11px 13px}
  .m{text-align:center}
  .m .v{font-size:17px;font-weight:700;font-variant-numeric:tabular-nums}
  .m .k{font-size:10.5px;color:var(--dim);margin-top:2px}
  .g{color:var(--green)} .r{color:var(--red)} .y{color:var(--yellow)}
  .a{color:var(--accent)}
</style>
</head>
<body>

<h1>__TITLE__</h1>
<div class="sub">__SUBTITLE__</div>

<div class="ctrl">
  <button id="play" class="pri">▶ 播放</button>
  <button id="prev">◀ 上一步</button>
  <button id="next">下一步 ▶</button>
  <button id="reset">⟲ 重置</button>
  <input type="range" id="scrub" min="0" max="0" value="0" step="1">
  <span class="step" id="stepbox">0 / 0</span>
  <select id="speed">
    <option value="1400">0.5×</option>
    <option value="800" selected>1×</option>
    <option value="420">2×</option>
    <option value="200">4×</option>
  </select>
</div>

<div class="grid">
  <!-- ① Scheduler -->
  <div class="panel">
    <h2><span class="num">1</span>Scheduler</h2>
    <div class="note">FCFS：waiting 队头拿不到空间时，后面的也不跳过</div>
    <div class="queue">
      <div class="qlab">WAITING</div>
      <div class="chips" id="q-wait"></div>
    </div>
    <div class="queue">
      <div class="qlab">RUNNING</div>
      <div class="chips" id="q-run"></div>
    </div>
    <div class="queue">
      <div class="qlab">FINISHED</div>
      <div class="chips" id="q-fin"></div>
    </div>
  </div>

  <!-- ③ BlockPool -->
  <div class="panel">
    <h2><span class="num">3</span>BlockPool（物理块池）</h2>
    <div class="note">
      每格一个物理块 · 上半是 block_id · 下半是 ref_cnt / 已存token
      · 填充高度 = 已存 token / block_size
    </div>
    <div class="blocks" id="pool"></div>
    <div class="poolfoot">
      <span>空闲块 <b id="pf-free">0</b></span>
      <span>最长连续空闲 <b id="pf-run">0</b></span>
      <span>空闲栈顶 <b id="pf-top">-</b></span>
    </div>
  </div>
</div>

<div class="grid">
  <!-- ② KVCacheManager -->
  <div class="panel">
    <h2><span class="num">2</span>KVCacheManager</h2>
    <div class="note">每个 running 请求占了几块 · 已装多少 token</div>
    <div id="mgr"></div>
  </div>

  <!-- ④ BlockTable -->
  <div class="panel">
    <h2><span class="num">4</span>BlockTable（逻辑块 → 物理块）</h2>
    <div class="note">这就是 PagedAttention 的核心：模型看见连续，物理上不连续</div>
    <div id="table"></div>
  </div>
</div>

<!-- ⑤ 数据流 -->
<div class="log">
  <h2><span class="num">5</span>本步数据流（这一步谁调用了谁）</h2>
  <div id="events"></div>
</div>

<!-- ⑥ 指标 -->
<div class="metrics">
  <div class="m"><div class="v a" id="m-util">0%</div><div class="k">显存利用率</div></div>
  <div class="m"><div class="v" id="m-alloc">0</div><div class="k">已分配块</div></div>
  <div class="m"><div class="v y" id="m-frag">0</div><div class="k">内部碎片(token)</div></div>
  <div class="m"><div class="v g" id="m-used">0</div><div class="k">已存 token</div></div>
  <div class="m"><div class="v" id="m-free">0</div><div class="k">空闲块</div></div>
</div>

<script>
const DATA = __DATA__;
const PALETTE = ["#4da3ff","#ffb84d","#3ddc84","#ff6b6b","#b78cff",
                 "#4dd8d8","#ff8cc8","#a3d94d","#ff9a4d","#6cb5ff",
                 "#c9d94d","#4dffb8"];
const colorOf = id => id == null ? null : PALETTE[id % PALETTE.length];

let idx = 0, timer = null, playing = false;

function chips(el, arr, cls, fmt) {
  el.innerHTML = arr.length
    ? arr.map(x => `<span class="chip ${cls}">${fmt(x)}</span>`).join("")
    : `<span class="empty">空</span>`;
}

function render() {
  const f = DATA.frames[idx];
  const bs = f.bs;

  /* --- ① 三个队列 --- */
  chips(document.getElementById("q-wait"), f.waiting, "wait",
        r => `req${r.id}·${r.prompt}t`);
  chips(document.getElementById("q-run"), f.running, "run",
        r => `req${r.id}·${r.tokens}/${r.max}`);
  chips(document.getElementById("q-fin"), f.finished, "fin",
        r => `req${r.id}`);

  /* --- ③ 物理块网格 --- */
  document.getElementById("pool").innerHTML = f.blocks.map(b => {
    const col = colorOf(b.owner);
    const ratio = b.ref ? (b.tokens / bs) : 0;
    const fill = col
      ? `height:${(ratio*100).toFixed(1)}%;background:${col};opacity:${0.30+0.70*ratio};`
      : "";
    const bd = col ? `border-color:${col}66;` : "";
    return `<div class="blk" style="${bd}" title="block ${b.id} · ref=${b.ref} · tokens=${b.tokens}/${bs}">
      <div class="fill" style="${fill}"></div>
      <div class="txt"><b>${b.id}</b><span>${b.ref ? b.tokens + '/' + bs : 'free'}</span></div>
    </div>`;
  }).join("");
  document.getElementById("pf-free").textContent = f.num_free;
  document.getElementById("pf-run").textContent = f.largest_run;
  document.getElementById("pf-top").textContent =
    f.free_stack.length ? f.free_stack[0] : '-';

  /* --- ② KVCacheManager：running 请求占块情况 --- */
  const mgr = document.getElementById("mgr");
  const rows = Object.keys(f.tables).map(rid => {
    const ids = f.tables[rid];
    const run = f.running.find(r => r.id === +rid);
    const gen = f.finished.find(r => r.id === +rid);
    const tokens = run ? run.tokens : (gen ? '—' : '?');
    const maxTok = run ? run.max : '';
    const col = colorOf(+rid);
    return `<div class="reqrow">
      <span class="dot" style="background:${col}"></span>
      <span class="rid">req${rid}</span>
      <span class="blklist">[${ids.join(', ')}]</span>
      <span class="cnt">${ids.length} 块</span>
    </div>`;
  }).join("");
  mgr.innerHTML = rows || `<div class="empty">暂无请求持有块</div>`;

  /* --- ④ BlockTable 明细 --- */
  const tbl = Object.keys(f.tables).map(rid => {
    const ids = f.tables[rid];
    const pairs = ids.map((p, i) => `L${i}→P${p}`).join("  ");
    const col = colorOf(+rid);
    return `<div class="reqrow">
      <span class="dot" style="background:${col}"></span>
      <span class="rid">req${rid}</span>
      <span class="blklist">${pairs || '（空）'}</span>
    </div>`;
  }).join("");
  document.getElementById("table").innerHTML =
    tbl || `<div class="empty">暂无块表</div>`;

  /* --- ⑤ 事件日志 --- */
  document.getElementById("events").innerHTML = f.events.map(e => {
    const label = {
      arrive:"到达", admit:"接纳", admit_fail:"分配失败",
      grow:"扩块", grow_fail:"扩块失败", generate:"生成",
      finish:"完成", idle:"空转"
    }[e.kind] || e.kind;
    return `<div class="ev"><span class="k k-${e.kind}">${label}</span>
      <span class="t">${e.text}</span></div>`;
  }).join("");

  /* --- ⑥ 指标 --- */
  const m = f.metrics;
  document.getElementById("m-util").textContent = (m.util*100).toFixed(1) + "%";
  document.getElementById("m-alloc").textContent = m.alloc_blocks;
  document.getElementById("m-frag").textContent = m.frag;
  document.getElementById("m-used").textContent = m.used;
  document.getElementById("m-free").textContent = m.free;

  /* --- 控制条 --- */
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
  if (v) {
    timer = setInterval(() => {
      if (idx >= DATA.frames.length - 1) { setPlaying(false); return; }
      idx++; render();
    }, +document.getElementById("speed").value);
  }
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


def write_player_html(
    frames: list[dict[str, Any]],
    path: str,
    title: str = "PagedAttention KV Cache 模拟器",
    subtitle: str = "",
) -> str:
    import pathlib

    html = (_TEMPLATE
            .replace("__TITLE__", title)
            .replace("__SUBTITLE__", subtitle)
            .replace("__DATA__", json.dumps({"frames": frames}, ensure_ascii=False)))
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(html, encoding="utf-8")
    return str(p)
