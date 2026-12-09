"""生成三篇实验报告的全部图表。

设计原则
--------
1. 标签用英文（学术规范 + 系统无中文字体）
2. 配色用 Okabe-Ito 色盲友好调色板
3. 统一风格：网格、去掉上右框线、dpi=170
4. 图表编号与报告章节对应（r1_/r2_/r3_ 前缀）

输出目录
--------
docs/figures/

用法
----
    python docs/generate_figures.py
"""

import pathlib

import matplotlib
matplotlib.use("Agg")           # 无显示环境

import matplotlib.pyplot as plt
import numpy as np

# ============================================================
# 全局风格
# ============================================================
plt.rcParams.update({
    "figure.dpi": 170,
    "savefig.dpi": 170,
    "savefig.bbox": "tight",
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 9,
    "lines.linewidth": 2.0,
    "lines.markersize": 6.5,
})

# Okabe-Ito 色盲友好配色
C_BLUE  = "#0072B2"   # fp16 / baseline
C_ORANGE= "#E69F00"   # int8
C_GREEN = "#009E73"   # int4
C_VERM  = "#D55E00"   # fp8 KV
C_PURP  = "#CC79A7"   # combo
C_GRAY  = "#666666"

OUT = pathlib.Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)


def save(fig, name):
    p = OUT / name
    fig.savefig(p)
    plt.close(fig)
    print(f"  [ok] {name}")


print("生成图表 →", OUT)

# ============================================================
# 共用数据
# ============================================================
# 模型：Qwen2.5-1.5B  L=28, n_kv=2, d_head=128, fp16
KV_BYTES_PER_TOKEN = 2 * 28 * 2 * 128 * 2      # = 28,672 B
WEIGHT_GB = 3.0                                 # fp16 权重


def kv_gb(ctx, conc=8):
    """并发 conc、上下文 ctx 时的 KV Cache（GB，十进制）。"""
    return KV_BYTES_PER_TOKEN * conc * ctx / 1e9


# ---------------- 报告一：并发 + 上下文 ----------------
CONC = [1, 2, 4, 8, 16]
R1_TTFT_C = [23.3, 34.6, 48.0, 77.2, 111.3]
R1_TPOT_C = [5.6, 5.8, 6.0, 6.0, 6.1]
R1_THRU_C = [172.9, 333.5, 630.7, 1214.5, 2314.5]

CTX3 = [2000, 4000, 8000, 16000, 30000]
R1_TTFT_L = [105.4, 139.3, 191.6, 314.8, 503.7]
R1_TPOT_L = [7.1, 7.2, 7.9, 8.4, 9.4]
R1_THRU_L = [897.2, 851.7, 715.1, 576.6, 441.4]

CTX_SHORT = [100, 500, 2000, 4000]
R1_TTFT_S = [69.1, 82.1, 115.6, 142.8]

# ---------------- 报告二：量化 ----------------
CTX4 = [500, 2000, 8000, 16000]
R2_TPOT = {
    "fp16": [6.1, 7.1, 7.9, 8.4],
    "int8": [3.9, 4.6, 5.2, 5.8],
    "int4": [3.2, 3.4, 4.0, 4.8],
}
R2_TTFT = {
    "fp16": [82.1, 105.4, 191.6, 314.8],
    "int8": [79.8, 111.9, 196.4, 287.6],
    "int4": [81.9, 100.8, 191.2, 291.5],
}
R2_THRU = {
    "fp16": [1091.6, 897.2, 715.1, 576.6],
    "int8": [1553.4, 1227.0, 912.8, 726.7],
    "int4": [1753.3, 1542.7, 1068.2, 778.1],
}

# ---------------- 报告三：KV Cache 量化 ----------------
R3_TPOT = {
    "fp16 + fp16 KV": [6.1, 7.1, 7.9, 8.4],
    "fp16 + fp8 KV":  [5.9, 7.0, 6.1, 6.5],
    "int4 + fp16 KV": [3.2, 3.4, 4.0, 4.8],
    "int4 + fp8 KV":  [4.7, 4.2, 3.7, 4.0],
}
R3_TTFT = {
    "fp16 + fp16 KV": [82.1, 105.4, 191.6, 314.8],
    "fp16 + fp8 KV":  [86.2, 108.9, 193.7, 270.5],
    "int4 + fp16 KV": [81.9, 100.8, 191.2, 291.5],
    "int4 + fp8 KV":  [89.1, 108.8, 200.8, 291.1],
}
R3_THRU = {
    "fp16 + fp16 KV": [1091.6, 897.2, 715.1, 576.6],
    "fp16 + fp8 KV":  [1118.4, 899.7, 861.7, 720.2],
    "int4 + fp16 KV": [1753.3, 1542.7, 1068.2, 778.1],
    "int4 + fp8 KV":  [1273.2, 1196.1, 1120.4, 859.7],
}

# ============================================================
# 报告一 · 图 1：吞吐随并发扩展（柱状 + 理想线性参考）
# ============================================================
print("\n[报告一]")
fig, ax = plt.subplots(figsize=(6.4, 4.0))
x = np.arange(len(CONC))
base = R1_THRU_C[0]
ideal = [c * base for c in CONC]

bars = ax.bar(x, R1_THRU_C, width=0.58, color=C_BLUE, alpha=0.85,
              edgecolor="white", linewidth=0.8, label="Measured")
ax.plot(x, ideal, "o--", color=C_GRAY, markersize=5.5, linewidth=1.6,
        label="Ideal linear scaling")

for i, (b, m) in enumerate(zip(ideal, R1_THRU_C)):
    eff = m / b * 100
    ax.text(i, m + 55, f"{eff:.0f}%", ha="center", va="bottom",
            fontsize=8.5, color="#33414d", fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([str(c) for c in CONC])
ax.set_xlabel("Concurrency (concurrent requests)")
ax.set_ylabel("System throughput (tokens/s)")
ax.set_title("Throughput scaling with concurrency\n"
             "(Qwen2.5-1.5B fp16, 500-token prompt, 128 output tokens)")
ax.legend(loc="upper left")
ax.set_ylim(0, max(ideal) * 1.18)
save(fig, "r1_fig1_throughput_scaling.png")

# ============================================================
# 报告一 · 图 2：TPOT 与 TTFT 随并发（双轴）
# ============================================================
fig, ax1 = plt.subplots(figsize=(6.4, 4.0))
ax2 = ax1.twinx()
ax2.grid(False)

l1 = ax1.plot(CONC, R1_TPOT_C, "o-", color=C_GREEN, label="TPOT (per-token)")
l2 = ax2.plot(CONC, R1_TTFT_C, "s--", color=C_VERM, label="TTFT (first token)")

ax1.set_xscale("log", base=2)
ax1.set_xticks(CONC)
ax1.set_xticklabels([str(c) for c in CONC])
ax1.set_xlabel("Concurrency (log scale)")
ax1.set_ylabel("TPOT (ms)", color=C_GREEN)
ax2.set_ylabel("TTFT (ms)", color=C_VERM)
ax1.tick_params(axis="y", colors=C_GREEN)
ax2.tick_params(axis="y", colors=C_VERM)
ax1.set_ylim(4.8, 6.8)
ax2.set_ylim(0, 130)

ax1.annotate("+9% only\nwhile throughput\nrises 13.4x",
             xy=(16, 6.1), xytext=(4.2, 5.0),
             fontsize=8.5, color=C_GREEN,
             arrowprops=dict(arrowstyle="->", color=C_GREEN, lw=1.2))

lines = l1 + l2
ax1.legend(lines, [ln.get_label() for ln in lines], loc="upper left")
ax1.set_title("Latency decomposition vs concurrency\n"
              "TPOT barely changes → decode is memory-bandwidth bound")
save(fig, "r1_fig2_latency_scaling.png")

# ============================================================
# 报告一 · 图 3：TTFT 随上下文（两段 + 线性拟合）
# ============================================================
fig, ax = plt.subplots(figsize=(6.4, 4.0))

all_ctx = CTX_SHORT + CTX3
all_ttft = R1_TTFT_S + R1_TTFT_L

# 线性拟合（用实验三的数据）
coef = np.polyfit(CTX3, R1_TTFT_L, 1)
xs = np.linspace(0, 32000, 100)
ax.plot(xs, np.polyval(coef, xs), "--", color=C_GRAY, linewidth=1.4,
        label=f"Linear fit: {np.polyval(coef, 0):.0f} ms + {coef[0]*1000:.2f} ms/1000 chars")

ax.scatter(CTX_SHORT, R1_TTFT_S, s=55, color=C_ORANGE, zorder=3,
           label="Experiment 2 (max_len=4K)")
ax.scatter(CTX3, R1_TTFT_L, s=55, color=C_BLUE, zorder=3,
           label="Experiment 3 (max_len=32K)")

ax.axhline(np.polyval(coef, 0), color=C_VERM, linestyle=":", linewidth=1.3)
ax.text(200, np.polyval(coef, 0) + 12,
        f"fixed overhead ≈ {np.polyval(coef, 0):.0f} ms",
        fontsize=8.5, color=C_VERM)

ax.set_xlabel("Prompt length (characters)")
ax.set_ylabel("TTFT (ms)")
ax.set_title("TTFT grows sub-linearly with context\n"
             "40× context → only 2.07× TTFT (fixed overhead dominates)")
ax.legend(loc="upper left", fontsize=8.5)
save(fig, "r1_fig3_ttft_vs_context.png")

# ============================================================
# 报告一 · 图 4：瓶颈转移（上下双面板，避免双轴歧义）
# ============================================================
fig, (ax_top, ax_bot) = plt.subplots(
    2, 1, figsize=(6.4, 6.1), sharex=True,
    gridspec_kw={"height_ratios": [1.0, 1.2], "hspace": 0.14},
)
kv_sizes = [kv_gb(t) for t in CTX3]
x = np.arange(len(CTX3))
labels_x = [f"{t//1000}K" if t >= 1000 else str(t) for t in CTX3]

# ---- 上：TPOT ----
ax_top.plot(x, R1_TPOT_L, "o-", color=C_VERM)
ax_top.set_ylabel("TPOT (ms)", color=C_VERM)
ax_top.tick_params(axis="y", colors=C_VERM)
ax_top.set_ylim(6.5, 10.0)
ax_top.set_title("Where does decode-step time go?\n"
                 "TPOT tracks KV-cache growth, while weights stay constant",
                 loc="left", fontsize=11)
for i_, v_ in enumerate(R1_TPOT_L):
    ax_top.annotate(f"{v_:.1f}", (x[i_], v_), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8.5, color=C_VERM)

# ---- 下：KV Cache vs 权重 ----
ax_bot.bar(x, kv_sizes, width=0.52, color=C_ORANGE, alpha=0.55,
           edgecolor=C_ORANGE, linewidth=1.1, label="KV cache (8 concurrent)")
ax_bot.axhline(WEIGHT_GB, color=C_BLUE, linestyle="--", linewidth=1.9,
               label="model weights (3.0 GB, constant)")
ax_bot.fill_between([-0.6, 4.6], 0, WEIGHT_GB, color=C_BLUE, alpha=0.08)
ax_bot.set_xticks(x)
ax_bot.set_xticklabels(labels_x)
ax_bot.set_xlabel("Context length (tokens)")
ax_bot.set_ylabel("Size (GB)")
ax_bot.set_ylim(0, 8.4)
ax_bot.set_xlim(-0.6, 4.6)
ax_bot.legend(loc="upper left", fontsize=8.8)

ax_bot.annotate("crossing point ≈ 16K\nKV cache overtakes weights",
                xy=(3, kv_sizes[3]), xytext=(0.75, 5.2),
                fontsize=8.5, color="#8a5a00",
                arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2))

save(fig, "r1_fig4_tpot_and_kvcache.png")

# ============================================================
# 报告一 · 图 5：每步读取字节（堆叠柱）
# ============================================================
fig, ax = plt.subplots(figsize=(6.4, 4.0))
x = np.arange(len(CTX3))
weights = [WEIGHT_GB] * len(CTX3)

ax.bar(x, weights, width=0.55, color=C_BLUE, alpha=0.85,
       edgecolor="white", label="Model weights")
ax.bar(x, kv_sizes, width=0.55, bottom=weights, color=C_ORANGE, alpha=0.85,
       edgecolor="white", label="KV cache (8 concurrent)")

for i, kv in enumerate(kv_sizes):
    total = weights[i] + kv
    ax.text(i, total + 0.18, f"{total:.1f} GB", ha="center",
            fontsize=8.5, fontweight="bold", color="#33414d")
    if kv > 0.3:
        ax.text(i, weights[i] + kv / 2, f"{kv:.1f}", ha="center", va="center",
                fontsize=8, color="white", fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([f"{t//1000}K" if t >= 1000 else str(t) for t in CTX3])
ax.set_xlabel("Context length (tokens)")
ax.set_ylabel("Bytes read per decode step (GB)")
ax.set_title("Decode-step memory traffic composition\n"
             "KV cache overtakes weights beyond 16K context")
ax.legend(loc="upper left")
ax.set_ylim(0, 11.5)
save(fig, "r1_fig5_bytes_stacked.png")

# ============================================================
# 报告二 · 图 1：TPOT 随上下文（三种精度）
# ============================================================
print("\n[报告二]")
fig, ax = plt.subplots(figsize=(6.4, 4.0))
styles = {"fp16": (C_BLUE, "o-"), "int8": (C_ORANGE, "s-"), "int4": (C_GREEN, "^-")}
for name, (col, mk) in styles.items():
    ax.plot(CTX4, R2_TPOT[name], mk, color=col, label=name)

ax.set_xscale("log", base=2)
ax.set_xticks(CTX4)
ax.set_xticklabels([str(c) for c in CTX4])
ax.set_xlabel("Context length (log scale, tokens)")
ax.set_ylabel("TPOT (ms)")
ax.set_title("TPOT vs context length across precisions\n"
             "int4 is ~2× faster than fp16; degradation with context is mild")
ax.legend(loc="upper left")
ax.set_ylim(2.6, 9.2)

for i, t in enumerate([500, 16000]):
    ax.annotate(f"{R2_TPOT['fp16'][i]/R2_TPOT['int4'][i]:.2f}×",
                xy=(t, R2_TPOT["int4"][i]), xytext=(t, R2_TPOT["int4"][i] - 0.9),
                fontsize=8.5, color=C_GREEN, ha="center",
                arrowprops=dict(arrowstyle="-", color=C_GREEN, lw=0.8))
save(fig, "r2_fig1_tpot_precision.png")

# ============================================================
# 报告二 · 图 2：TTFT 随上下文（三种精度）
# ============================================================
fig, ax = plt.subplots(figsize=(6.4, 4.0))
for name, (col, mk) in styles.items():
    ax.plot(CTX4, R2_TTFT[name], mk, color=col, label=name)

ax.set_xscale("log", base=2)
ax.set_xticks(CTX4)
ax.set_xticklabels([str(c) for c in CTX4])
ax.set_xlabel("Context length (log scale, tokens)")
ax.set_ylabel("TTFT (ms)")
ax.set_title("TTFT vs context length across precisions\n"
             "Quantization barely affects prefill (compute-bound)")
ax.legend(loc="upper left")
save(fig, "r2_fig2_ttft_precision.png")

# ============================================================
# 报告二 · 图 3：模型大小 理论 vs 实测
# ============================================================
fig, ax = plt.subplots(figsize=(5.8, 4.0))
labels = ["fp16", "int8\n(GPTQ)", "int4\n(AWQ)"]
theoretical = [2.9, 1.45, 0.725]
actual = [2.9, 1.7, 1.6]
x = np.arange(3)
w = 0.34

ax.bar(x - w/2, theoretical, w, label="Theoretical (bit-width)",
       color=C_GRAY, alpha=0.55, edgecolor="white")
ax.bar(x + w/2, actual, w, label="Actual (disk size)",
       color=C_BLUE, alpha=0.9, edgecolor="white")

for i in range(3):
    ax.text(i - w/2, theoretical[i] + 0.06, f"{theoretical[i]:.2f}",
            ha="center", fontsize=8.5, color="#444")
    ax.text(i + w/2, actual[i] + 0.06, f"{actual[i]:.2f}",
            ha="center", fontsize=8.5, fontweight="bold", color=C_BLUE)

ax.annotate("embedding (466 MB)\nstays fp16",
            xy=(2 + w/2 + 0.13, 1.72), xytext=(1.32, 2.52),
            fontsize=8.5, color=C_VERM,
            arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.2))

ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Model size (GiB)")
ax.set_title("Theoretical vs actual model size\n"
             "int4 only saves 6% over int8 — embedding cannot be quantized")
ax.legend(loc="upper right")
ax.set_ylim(0, 3.5)
save(fig, "r2_fig3_size_theory_vs_actual.png")

# ============================================================
# 报告二 · 图 4：加速比随上下文
# ============================================================
fig, ax = plt.subplots(figsize=(6.0, 4.0))
sp_i8 = [R2_TPOT["fp16"][i] / R2_TPOT["int8"][i] for i in range(4)]
sp_i4 = [R2_TPOT["fp16"][i] / R2_TPOT["int4"][i] for i in range(4)]

ax.plot(CTX4, sp_i4, "^-", color=C_GREEN, label="int4 vs fp16")
ax.plot(CTX4, sp_i8, "s-", color=C_ORANGE, label="int8 vs fp16")
ax.axhline(2.0, color=C_GRAY, linestyle=":", linewidth=1.3)
ax.text(520, 2.03, "2.0× reference", fontsize=8.5, color=C_GRAY)

ax.set_xscale("log", base=2)
ax.set_xticks(CTX4)
ax.set_xticklabels([str(c) for c in CTX4])
ax.set_xlabel("Context length (log scale, tokens)")
ax.set_ylabel("TPOT speedup vs fp16")
ax.set_title("Quantization speedup decays with context\n"
             "unquantized KV cache dilutes the benefit")
ax.legend(loc="lower left")
ax.set_ylim(1.2, 2.35)
save(fig, "r2_fig4_speedup_vs_context.png")

# ============================================================
# 报告三 · 图 1：四档配置 TPOT
# ============================================================
print("\n[报告三]")
configs = {
    "fp16 + fp16 KV": (C_BLUE, "o-"),
    "fp16 + fp8 KV":  (C_VERM, "s--"),
    "int4 + fp16 KV": (C_GREEN, "^-"),
    "int4 + fp8 KV":  (C_PURP, "D-"),
}

fig, ax = plt.subplots(figsize=(6.6, 4.2))
for name, (col, mk) in configs.items():
    ax.plot(CTX4, R3_TPOT[name], mk, color=col, label=name)

ax.set_xscale("log", base=2)
ax.set_xticks(CTX4)
ax.set_xticklabels([str(c) for c in CTX4])
ax.set_xlabel("Context length (log scale, tokens)")
ax.set_ylabel("TPOT (ms)")
ax.set_title("TPOT across weight / KV-cache precision combinations\n"
             "combination wins at long context; weight-only wins at short")
ax.legend(loc="upper left", fontsize=8.5)
ax.set_ylim(2.8, 9.2)
save(fig, "r3_fig1_tpot_four_configs.png")

# ============================================================
# 报告三 · 图 2：⭐ 交叉点（核心图）
# ============================================================
fig, ax = plt.subplots(figsize=(6.6, 4.3))

sp_w = [R3_TPOT["fp16 + fp16 KV"][i] / R3_TPOT["int4 + fp16 KV"][i] for i in range(4)]
sp_kv = [R3_TPOT["fp16 + fp16 KV"][i] / R3_TPOT["fp16 + fp8 KV"][i] for i in range(4)]
sp_raw = [R3_TPOT["fp16 + fp16 KV"][i] / R3_TPOT["int4 + fp8 KV"][i] for i in range(4)]

ax.plot(CTX4, sp_w, "^-", color=C_GREEN, label="weight-only (int4 + fp16 KV)")
ax.plot(CTX4, sp_kv, "s--", color=C_VERM, label="KV-only (fp16 w + fp8 KV)")
ax.plot(CTX4, sp_raw, "D-", color=C_PURP, label="both (int4 + fp8 KV)")

# 交叉点阴影
ax.axvspan(3000, 6000, color="#f0f0f0", zorder=0)
ax.text(4200, 1.32, "crossover\n≈4K–8K", ha="center", fontsize=8.5,
        color="#555", style="italic")

ax.annotate("KV quantization alone\nbarely helps",
            xy=(2000, sp_kv[1]), xytext=(560, 1.42),
            fontsize=8.5, color=C_VERM,
            arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.1))

ax.text(15200, 2.30, "both = best", ha="right", va="center",
        fontsize=9, color=C_PURP, fontweight="bold")

ax.axhline(1.0, color="#999", linewidth=0.9)

ax.set_xscale("log", base=2)
ax.set_xticks(CTX4)
ax.set_xticklabels([str(c) for c in CTX4])
ax.set_xlabel("Context length (log scale, tokens)")
ax.set_ylabel("TPOT speedup vs fp16+fp16KV baseline")
ax.set_title("The crossover: which optimization to apply depends on context length\n"
             "short context → weight-only;  long context → weight + KV")
ax.legend(loc="upper left", fontsize=8.5)
ax.set_ylim(0.85, 2.4)
save(fig, "r3_fig2_crossover.png")

# ============================================================
# 报告三 · 图 3：吞吐
# ============================================================
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for name, (col, mk) in configs.items():
    ax.plot(CTX4, R3_THRU[name], mk, color=col, label=name)

ax.set_xscale("log", base=2)
ax.set_xticks(CTX4)
ax.set_xticklabels([str(c) for c in CTX4])
ax.set_xlabel("Context length (log scale, tokens)")
ax.set_ylabel("Output throughput (tokens/s)")
ax.set_title("System throughput across configurations\n"
             "at 16K: int4+fp8KV reaches 860 tok/s vs 577 baseline (1.49×)")
ax.legend(loc="lower left", fontsize=8.5)
save(fig, "r3_fig3_throughput_four_configs.png")

# ============================================================
# 报告三 · 图 4：TTFT
# ============================================================
fig, ax = plt.subplots(figsize=(6.6, 4.2))
for name, (col, mk) in configs.items():
    ax.plot(CTX4, R3_TTFT[name], mk, color=col, label=name)

ax.annotate("FP8 KV cuts TTFT 14%\nat 16K context",
            xy=(16000, 270.5), xytext=(2300, 250),
            fontsize=8.5, color=C_VERM,
            arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.1))

ax.set_xscale("log", base=2)
ax.set_xticks(CTX4)
ax.set_xticklabels([str(c) for c in CTX4])
ax.set_xlabel("Context length (log scale, tokens)")
ax.set_ylabel("TTFT (ms)")
ax.set_title("TTFT across configurations\n"
             "FP8 KV also helps prefill at long context (fewer KV bytes to read)")
ax.legend(loc="upper left", fontsize=8.5)
save(fig, "r3_fig4_ttft_four_configs.png")

print(f"\n完成，图片输出到 {OUT}")


# ============================================================
# 报告四 · 图 1：各配置的相对 PPL 退化
# ============================================================
print("\n[报告四]")
SAMPLES = ["中文散文", "中文技术", "英文", "代码"]
R4_PPL = {
    "fp16 (baseline)": [9.010, 10.706, 12.195, 2.391],
    "int4 weights":    [9.878, 11.324, 12.766, 2.688],
    "fp8 KV":          [12.145, 12.003, 13.750, 3.380],
    "int4 + fp8 KV":   [13.193, 12.148, 13.157, 3.116],
}
base = R4_PPL["fp16 (baseline)"]

fig, ax = plt.subplots(figsize=(7.0, 4.2))
x = np.arange(len(SAMPLES))
w = 0.2
colors = [C_BLUE, C_GREEN, C_VERM, C_PURP]
names = list(R4_PPL.keys())

for k, (name, col) in enumerate(zip(names, colors)):
    degr = [(R4_PPL[name][i] / base[i] - 1) * 100 for i in range(len(SAMPLES))]
    ax.bar(x + (k - 1.5) * w, degr, w, color=col, alpha=0.88,
           edgecolor="white", linewidth=0.8, label=name)

ax.axhline(0, color="#333", linewidth=1.0)
ax.set_xticks(x)
ax.set_xticklabels(SAMPLES)
ax.set_xlabel("Text sample")
ax.set_ylabel("Perplexity increase vs fp16 (%)")
ax.set_title("Quality cost of quantization\n"
             "FP8 KV cache costs ~3× more than int4 weight quantization")
ax.legend(loc="upper left", fontsize=8.8)
ax.set_ylim(-6, 55)

ax.annotate("FP8 KV hurts code most\n(+41%)",
            xy=(3 + 0.5 * w, 41.4), xytext=(1.55, 46),
            fontsize=8.5, color=C_VERM,
            arrowprops=dict(arrowstyle="->", color=C_VERM, lw=1.1))
save(fig, "r4_fig1_ppl_degradation.png")

# ============================================================
# 报告四 · 图 2：加速-质量性价比
# ============================================================
fig, ax = plt.subplots(figsize=(6.4, 4.2))

cfg = ["int4 weights", "fp8 KV", "int4 + fp8 KV"]
speedup = [1.75, 1.29, 2.10]          # 16K 上下文的 TPOT 加速
ppl_cost = [6.9, 20.3, 21.3]
efficiency = [(s - 1) / p for s, p in zip(speedup, ppl_cost)]

bars = ax.bar(np.arange(3), efficiency, width=0.55,
              color=[C_GREEN, C_VERM, C_PURP], alpha=0.88,
              edgecolor="white", linewidth=1.0)

for i, (e, s, p) in enumerate(zip(efficiency, speedup, ppl_cost)):
    ax.text(i, e + 0.004, f"{e:.3f}", ha="center", fontsize=10,
            fontweight="bold", color="#33414d")
    if e > 0.05:
        ax.text(i, e * 0.45, f"{s:.2f}× speedup\n+{p:.1f}% PPL",
                ha="center", fontsize=8.2, color="white", fontweight="bold")
    else:
        ax.text(i, 0.031, f"{s:.2f}× speedup\n+{p:.1f}% PPL",
                ha="center", fontsize=8.2, color="#8a4000", fontweight="bold")

ax.set_xticks(np.arange(3))
ax.set_xticklabels(cfg)
ax.set_ylabel("Speedup gained per 1% PPL cost")
ax.set_title("Quality-adjusted efficiency of quantization\n"
             "int4 weights is ~8× more cost-effective than FP8 KV cache")
ax.set_ylim(0, 0.155)

ax.annotate("≈ 7.8× better",
            xy=(1, 0.014), xytext=(1.35, 0.085),
            fontsize=9, color="#33414d", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#666", lw=1.2))
save(fig, "r4_fig2_cost_effectiveness.png")


# ============================================================
# 报告五 · 图 1：Prefix Caching 的 TTFT 断崖
# ============================================================
print("\n[报告五]")
RUNS = {
    "Caching ON (run 3)": [207.5, 54.5, 57.4, 55.5, 59.2, 52.0],
    "Caching OFF (control)": [205.7, 191.1, 186.8, 185.1, 186.6, 183.3],
}
run_colors = [C_GREEN, C_VERM]
markers = ["o", "s"]

fig, ax = plt.subplots(figsize=(6.6, 4.2))
x = np.arange(1, 7)

for (name, vals), col, mk in zip(RUNS.items(), run_colors, markers):
    ax.plot(x, vals, mk + "-", color=col, label=name, alpha=0.9)

ax.axvspan(0.6, 1.4, color="#ffe8e8", zorder=0)
ax.text(1, 330, "cache MISS", ha="center", fontsize=8.5, color="#b33")
ax.axvspan(1.6, 6.4, color="#eaf7ef", zorder=0)
ax.text(4, 330, "cache HIT  (prefix reused)", ha="center",
        fontsize=8.5, color="#2a7a4a")

ax.annotate("3.4× gap\nafter first request",
            xy=(2, 58), xytext=(2.9, 210),
            fontsize=9, color="#33414d", fontweight="bold",
            arrowprops=dict(arrowstyle="->", color="#666", lw=1.3))

ax.set_xticks(x)
ax.set_xlabel("Request index (sequential)")
ax.set_ylabel("TTFT (ms)")
ax.set_title("Prefix caching: A/B comparison (same prompt, only the flag differs)\n"
             " + ~30-char suffix per request")
ax.legend(loc="upper right", fontsize=8.8)
ax.set_ylim(0, 400)
save(fig, "r5_fig1_prefix_cache_ttft.png")


# ============================================================
# 报告五 · 图 2：前缀长度扫描
# ============================================================
SWEEP_L = [500, 1000, 2000, 4000, 8000, 16000]
SWEEP_MISS = [39.6, 45.1, 58.4, 98.7, 187.3, 385.7]
SWEEP_HIT = [26.0, 28.2, 30.8, 36.8, 55.5, 81.9]
SWEEP_SP = [1.52, 1.60, 1.90, 2.68, 3.37, 4.71]

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(10.2, 4.0),
    gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.26},
)

# --- 左：MISS / HIT 随长度 ---
ax1.plot(SWEEP_L, SWEEP_MISS, "o-", color=C_VERM, label="cache MISS")
ax1.plot(SWEEP_L, SWEEP_HIT, "s-", color=C_GREEN, label="cache HIT")
ax1.set_xscale("log", base=2)
ax1.set_xticks(SWEEP_L)
ax1.set_xticklabels([f"{L//1000}K" if L >= 1000 else str(L) for L in SWEEP_L])
ax1.set_xlabel("Shared prefix length (chars, log scale)")
ax1.set_ylabel("TTFT (ms)")
ax1.set_title("TTFT vs prefix length", fontsize=10.5)
ax1.legend(loc="upper left", fontsize=8.8)
ax1.annotate("slope ratio ≈ 6.2×\n(0.0223 vs 0.0036 ms/char)",
             xy=(8000, 120), xytext=(700, 240),
             fontsize=8.3, color="#33414d",
             arrowprops=dict(arrowstyle="->", color="#777", lw=1.0))

# --- 右：加速比 ---
ax2.plot(SWEEP_L, SWEEP_SP, "D-", color=C_BLUE)
ax2.axhline(6.2, color=C_GRAY, linestyle=":", linewidth=1.4)
ax2.text(560, 6.35, "theoretical ceiling ≈ 6.2×", fontsize=8.3, color=C_GRAY)
for L, sp in zip(SWEEP_L, SWEEP_SP):
    ax2.annotate(f"{sp:.2f}×", (L, sp), textcoords="offset points",
                 xytext=(0, 8), ha="center", fontsize=8)
ax2.set_xscale("log", base=2)
ax2.set_xticks(SWEEP_L)
ax2.set_xticklabels([f"{L//1000}K" if L >= 1000 else str(L) for L in SWEEP_L])
ax2.set_xlabel("Shared prefix length (chars, log scale)")
ax2.set_ylabel("TTFT speedup (MISS / HIT)")
ax2.set_title("Speedup grows with prefix length", fontsize=10.5)
ax2.set_ylim(1.0, 7.2)

save(fig, "r5_fig2_prefix_length_sweep.png")


# ============================================================
# 报告六 · 图 1：跨硬件 TPOT 对比 + 比值
# ============================================================
print("\n[报告六]")
R6_CTX = [500, 2000, 8000, 16000]
R6_4080 = [6.1, 7.1, 7.9, 8.4]
R6_4090 = [5.0, 5.4, 6.0, 6.4]

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(10.2, 4.0),
    gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.28},
)

# --- 左：两块卡的 TPOT ---
ax1.plot(R6_CTX, R6_4080, "o-", color=C_BLUE,
         label="RTX 4080 (32GB, ~717 GB/s)")
ax1.plot(R6_CTX, R6_4090, "s-", color=C_ORANGE,
         label="RTX 4090 (48GB, ~943 GB/s)")
ax1.set_xscale("log", base=2)
ax1.set_xticks(R6_CTX)
ax1.set_xticklabels([f"{t//1000}K" if t >= 1000 else str(t) for t in R6_CTX])
ax1.set_xlabel("Context length (tokens, log scale)")
ax1.set_ylabel("TPOT (ms)")
ax1.set_title("TPOT on two GPUs (same model / code / method)", fontsize=10.5)
ax1.legend(loc="upper left", fontsize=8.5)
ax1.set_ylim(4.4, 9.2)

# --- 右：比值 ---
ratios = [a / b for a, b in zip(R6_4080, R6_4090)]
ax2.plot(R6_CTX, ratios, "D-", color=C_GREEN)
ax2.axhline(1.315, color=C_GRAY, linestyle="--", linewidth=1.3)
ax2.axhspan(1.305, 1.325, color=C_GREEN, alpha=0.10)

for c, r in zip(R6_CTX, ratios):
    ax2.annotate(f"{r:.2f}", (c, r), textcoords="offset points",
                 xytext=(0, 9), ha="center", fontsize=8.5)

ax2.text(700, 1.335, "bandwidth ratio ≈ 1.315\n(constant across context)",
         fontsize=8.3, color="#2a7a4a")
ax2.set_xscale("log", base=2)
ax2.set_xticks(R6_CTX)
ax2.set_xticklabels([f"{t//1000}K" if t >= 1000 else str(t) for t in R6_CTX])
ax2.set_xlabel("Context length (tokens, log scale)")
ax2.set_ylabel("TPOT ratio  (4080 / 4090)")
ax2.set_title("The ratio is constant → memory-bound confirmed", fontsize=10.5)
ax2.set_ylim(1.15, 1.40)

save(fig, "r6_fig1_tpot_cross_gpu.png")


# ============================================================
# 报告七 · 图 1：延迟分位数分布
# ============================================================
print("\n[报告七]")
PCT_LBL = ["mean", "P50", "P90", "P95", "P99", "max"]
R7_TTFT_8 = [38.9, 40.2, 45.9, 46.5, 48.0, 48.2]
R7_TTFT_32 = [78.1, 78.3, 107.1, 107.5, 108.9, 109.4]
R7_E2E_8 = [347.6, 348.6, 357.5, 359.4, 360.4, 360.7]
R7_E2E_32 = [390.0, 394.9, 416.3, 417.0, 418.0, 418.3]

fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(10.4, 4.1),
    gridspec_kw={"wspace": 0.30},
)

x = np.arange(len(PCT_LBL))
w = 0.36

for ax, d8, d32, title, unit in [
    (ax1, R7_TTFT_8, R7_TTFT_32, "TTFT percentiles", "ms"),
    (ax2, R7_E2E_8, R7_E2E_32, "End-to-end latency percentiles", "ms"),
]:
    ax.bar(x - w/2, d8, w, color=C_BLUE, alpha=0.88,
           edgecolor="white", label="concurrency 8")
    ax.bar(x + w/2, d32, w, color=C_ORANGE, alpha=0.88,
           edgecolor="white", label="concurrency 32")
    ax.set_xticks(x)
    ax.set_xticklabels(PCT_LBL)
    ax.set_ylabel(f"Latency ({unit})")
    ax.set_title(title, fontsize=10.5)
    ax.legend(loc="upper left", fontsize=8.8)
    ax.set_ylim(0, max(max(d8), max(d32)) * 1.28)

ax1.annotate("P99/P50 = 1.19", xy=(4, 48.0), xytext=(2.2, 62),
             fontsize=8.5, color="#33414d",
             arrowprops=dict(arrowstyle="->", color="#777", lw=1.0))
ax2.annotate("P99/P50 = 1.03\n(very stable)",
             xy=(4, 360.4), xytext=(2.3, 395),
             fontsize=8.5, color="#33414d",
             arrowprops=dict(arrowstyle="->", color="#777", lw=1.0))

fig.suptitle("Latency distribution: tails are tight, TTFT tail is looser than end-to-end",
             fontsize=11, y=1.02)
save(fig, "r7_fig1_latency_percentiles.png")

# ============================================================
# 报告七 · 图 2：静态 vs 连续批处理（三个到达间隔）
# ============================================================
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(10.4, 4.1),
    gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.30},
)

INTV = ["0.15 s", "0.05 s", "0.01 s"]
THRU_A = [859.3, 865.4, 872.4]
THRU_B = [459.5, 1141.0, 1290.4]
RATIO = [b / a for a, b in zip(THRU_A, THRU_B)]

x = np.arange(len(INTV))
w = 0.36

ax1.bar(x - w/2, THRU_A, w, color=C_BLUE, alpha=0.88,
        edgecolor="white", label="A: static batching")
ax1.bar(x + w/2, THRU_B, w, color=C_GREEN, alpha=0.88,
        edgecolor="white", label="B: continuous batching")
for i in range(len(INTV)):
    ax1.text(i - w/2, THRU_A[i] + 25, f"{THRU_A[i]:.0f}",
             ha="center", fontsize=8.5, color=C_BLUE, fontweight="bold")
    ax1.text(i + w/2, THRU_B[i] + 25, f"{THRU_B[i]:.0f}",
             ha="center", fontsize=8.5, color=C_GREEN, fontweight="bold")
ax1.set_xticks(x)
ax1.set_xticklabels([f"{v}\n({r:.2f}×)" for v, r in zip(INTV, RATIO)], fontsize=9)
ax1.set_xlabel("Request arrival interval (smaller = faster arrival)")
ax1.set_ylabel("Throughput (tokens/s)")
ax1.set_title("Throughput: B only wins when the system saturates", fontsize=10.3)
ax1.legend(loc="upper left", fontsize=8.8)
ax1.set_ylim(0, 1520)

# --- 右：比值随间隔收敛 ---
ax2.plot(range(3), RATIO, "o-", color=C_GREEN, markersize=8)
ax2.axhline(1.0, color="#999", linewidth=1.0, linestyle="--")
ax2.axhspan(1.5, 1.8, color=C_GREEN, alpha=0.10)
ax2.text(0.05, 1.66, "estimated true advantage\n1.5–1.8×",
         fontsize=8.3, color="#2a7a4a")
for i, r in enumerate(RATIO):
    ax2.annotate(f"{r:.2f}×", (i, r), textcoords="offset points",
                 xytext=(0, 12), ha="center", fontsize=9, fontweight="bold")
ax2.set_xticks(range(3))
ax2.set_xticklabels(INTV)
ax2.set_xlabel("Arrival interval")
ax2.set_ylabel("Throughput ratio B/A")
ax2.set_title("The advantage converges as arrival saturates the system",
              fontsize=10.3)
ax2.set_ylim(0.3, 1.95)

save(fig, "r7_fig2_static_vs_continuous.png")


# ============================================================
# 报告八 · 图 1：抢占关闭 vs 开启
# ============================================================
print("\n[报告八]")
R8_SCEN = ["basic\n(24=24)", "stress\n(32>24)", "burst\n(48>24)", "heavy\n(96>24)"]
R8_OFF = [6, 0, 0, 0]
R8_ON = [6, 8, 12, 24]
R8_LOST = [0, 56, 128, 384]

fig, ax = plt.subplots(figsize=(7.2, 4.2))
x = np.arange(4)
w = 0.36
ax.bar(x - w/2, R8_OFF, w, color=C_VERM, alpha=0.85, edgecolor="white",
       label="preemption OFF")
ax.bar(x + w/2, R8_ON, w, color=C_GREEN, alpha=0.85, edgecolor="white",
       label="preemption ON")

for i in range(4):
    ax.text(i - w/2, R8_OFF[i] + 0.5, str(R8_OFF[i]), ha="center",
            fontsize=9, color=C_VERM, fontweight="bold")
    ax.text(i + w/2, R8_ON[i] + 0.5, str(R8_ON[i]), ha="center",
            fontsize=9, color=C_GREEN, fontweight="bold")
    if R8_LOST[i]:
        ax.text(i + w/2, R8_ON[i] / 2, f"{R8_LOST[i]}\nlost", ha="center",
                va="center", fontsize=7.5, color="white", fontweight="bold")

ax.axhline(0, color="#333", linewidth=1)
ax.set_xticks(x)
ax.set_xticklabels(R8_SCEN, fontsize=9)
ax.set_xlabel("Scenario (peak demand vs capacity, blocks)")
ax.set_ylabel("Requests completed")
ax.set_title("Preemption is mandatory under overload\n"
             "OFF: deadlock (0 completed)  ·  ON: all complete, cost = lost tokens")
ax.legend(loc="upper left", fontsize=9)
ax.set_ylim(0, 30)
save(fig, "r8_fig1_preemption.png")

# ============================================================
# 报告八 · 图 2：连续分配 vs 分页分配（Fig 3）
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.9),
                               gridspec_kw={"wspace": 0.30})
names = ["contiguous\n(reserve)", "paged\n(vLLM)"]
colors = [C_VERM, C_GREEN]

ax1.bar(names, [252, 64], color=colors, alpha=0.85, edgecolor="white", width=0.5)
for i, v in enumerate([252, 64]):
    ax1.text(i, v + 6, str(v), ha="center", fontsize=11, fontweight="bold")
ax1.set_ylabel("Peak internal fragmentation (tokens)")
ax1.set_title("Internal fragmentation\n(252 -> 64, i.e. 3.9x less)", fontsize=10)

ax2.bar(names, [6, 8], color=colors, alpha=0.85, edgecolor="white", width=0.5)
for i, v in enumerate([6, 8]):
    ax2.text(i, v + 0.15, str(v), ha="center", fontsize=11, fontweight="bold")
ax2.set_ylabel("Peak concurrent requests")
ax2.set_title("Peak concurrency\n(6 -> 8, i.e. 1.33x more)", fontsize=10)
ax2.set_ylim(0, 10)

save(fig, "r8_fig2_contiguous_vs_paged.png")

# ============================================================
# 报告八 · 图 3：前缀共享
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.9),
                               gridspec_kw={"wspace": 0.32})
nm = ["no sharing", "prefix sharing"]

ax1.bar(nm, [6, 11], color=[C_ORANGE, C_PURP], alpha=0.85,
        edgecolor="white", width=0.5)
for i, v in enumerate([6, 11]):
    ax1.text(i, v + 0.2, str(v), ha="center", fontsize=11, fontweight="bold")
ax1.set_ylabel("Peak concurrent requests")
ax1.set_title("Concurrency improves 1.83x\n(more requests fit in same memory)",
              fontsize=10)
ax1.set_ylim(0, 14)

ax2.bar(nm, [7, 16], color=[C_ORANGE, C_PURP], alpha=0.85,
        edgecolor="white", width=0.5)
for i, v in enumerate([7, 16]):
    ax2.text(i, v + 0.3, str(v), ha="center", fontsize=11, fontweight="bold")
ax2.set_ylabel("Preemption count")
ax2.set_title("Preemption goes UP, not down\n(more concurrency -> more contention)",
              fontsize=10)
ax2.set_ylim(0, 20)

save(fig, "r8_fig3_prefix_sharing.png")
