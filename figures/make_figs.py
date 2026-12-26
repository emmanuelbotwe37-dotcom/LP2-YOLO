"""Regenerate Fig. 1 and Fig. 3 of the LP2-YOLO paper from the values reported in the paper.

Usage: python figures/make_figs.py <output_dir>
"""
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1] if len(sys.argv) > 1 else "."

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,          # TrueType, not Type 3
    "font.family": "STIXGeneral", "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "savefig.dpi": 600,
})
COL_W = 3.5  # IEEE single-column width, inches

# ---------------- Fig. 1: FLOP attribution (values from Fig. 1 / Sec. III-B) ----------------
mod_names = ["Other\n(conv/neck/head)", "DASI", "MFAM", "IEMA"]
mod_vals = [72.8, 13.5, 13.3, 0.4]
mod_cols = ["#B0B7C3", "#D1495B", "#3E7CB1", "#7A9E7E"]
res_names = ["stride-4\n(160 px)", "stride-8\n(80 px)", "stride-16\n(40 px)", "stride-32\n(20 px)"]
res_vals = [16.0, 28.0, 23.1, 14.1]
res_cols = ["#D1495B", "#E8955A", "#7FA7C9", "#B0B7C3"]

fig, (a, b) = plt.subplots(1, 2, figsize=(COL_W, 1.6), gridspec_kw={"wspace": 0.42})
bars = a.bar(range(4), mod_vals, color=mod_cols, edgecolor="black", linewidth=0.5, width=0.7)
for r, v in zip(bars, mod_vals):
    a.text(r.get_x() + r.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.5)
a.set_xticks(range(4)); a.set_xticklabels(mod_names, fontsize=6)
a.set_ylabel("Share of total FLOPs (%)"); a.set_ylim(0, 85)
a.set_title("(a) By module type")
a.annotate("removed in LP2-YOLO:\nmean $\\Delta$mAP@0.5 = $-$0.0001\n(three paired seeds)",
           xy=(1, 14.5), xytext=(2.25, 44), fontsize=5.8, color="#D1495B", ha="center",
           arrowprops=dict(arrowstyle="->", color="#D1495B", lw=0.6))

bars = b.bar(range(4), res_vals, color=res_cols, edgecolor="black", linewidth=0.5, width=0.7)
for r, v in zip(bars, res_vals):
    b.text(r.get_x() + r.get_width() / 2, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.5)
b.set_xticks(range(4)); b.set_xticklabels(res_names, fontsize=5.2)
b.set_ylim(0, 38)
b.set_title("(b) By output resolution")
b.text(0.03, 0.96, "stride 4 + 8 = 44%", transform=b.transAxes, fontsize=6.5,
       color="#D1495B", va="top")
for ax in (a, b):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
fig.savefig(f"{out}/fig1_flops.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(f"{out}/fig1_flops.png", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)

# ---------------- Fig. 3: accuracy-latency (values from Table III) ----------------
pts = {  # name: (GPU b1 ms, mAP@0.5 mean, std)
    "YOLOv11-s":     (5.63, 0.3724, 0.0010),
    "MASF-YOLO-s":   (17.87, 0.4230, 0.0023),
    "LP2-YOLO":      (16.55, 0.4229, 0.0042),
    "LP2-YOLO-lite": (14.75, 0.4048, 0.0011),
}
style = {
    "YOLOv11-s":     dict(marker="o", color="#4D4D4D", ms=5),
    "MASF-YOLO-s":   dict(marker="s", color="#D1495B", ms=5),
    "LP2-YOLO":      dict(marker="*", color="#2E8B57", ms=9),
    "LP2-YOLO-lite": dict(marker="^", color="#3E7CB1", ms=5.5),
}
fig, ax = plt.subplots(figsize=(COL_W, 2.05))
# Pareto frontier (non-dominated points: baseline -> lite -> LP2-YOLO), drawn as a staircase
front = sorted([pts[k] for k in ("YOLOv11-s", "LP2-YOLO-lite", "LP2-YOLO")])
xs, ys = [front[0][0]], [front[0][1]]
for (x, y, _) in front[1:]:
    xs += [x, x]; ys += [ys[-1], y]
ax.plot(xs, ys, ls="--", lw=0.7, color="#999999", zorder=1, label="efficiency frontier")
for k, (x, y, s) in pts.items():
    ax.errorbar(x, y, yerr=s, fmt="none", ecolor=style[k]["color"], elinewidth=0.7, capsize=2, zorder=2)
    ax.plot(x, y, ls="none", markeredgecolor="black", markeredgewidth=0.5, zorder=3, **style[k])
ax.annotate("", xy=(16.75, 0.4229), xytext=(17.67, 0.4229),
            arrowprops=dict(arrowstyle="->", color="#2E8B57", lw=1.0))
ax.text(17.0, 0.4284, "same mAP, $-$7% latency", ha="center", fontsize=6.5, color="#2E8B57")
ax.text(5.63 + 0.45, 0.3724 - 0.0005, "YOLOv11-s", fontsize=7, va="center")
ax.text(17.87 + 0.1, 0.4230 - 0.0045, "MASF-YOLO-s", fontsize=7, va="top", ha="center")
ax.text(16.55 - 0.45, 0.4229, "LP2-YOLO", fontsize=7, ha="right", va="center",
        color="#2E8B57", fontweight="bold")
ax.text(14.75 + 0.35, 0.4048 - 0.0012, "LP2-YOLO-lite", fontsize=7, va="top", color="#3E7CB1")
ax.set_xlabel("GPU batch-1 latency (ms, RTX 3060)  $\\leftarrow$ faster")
ax.set_ylabel("VisDrone2019 val mAP@0.5")
ax.set_xlim(4.0, 19.6); ax.set_ylim(0.365, 0.431)
ax.grid(True, lw=0.3, alpha=0.5)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(loc="lower right", frameon=False)
fig.savefig(f"{out}/fig3_acc_latency.pdf", bbox_inches="tight", pad_inches=0.02)
fig.savefig(f"{out}/fig3_acc_latency.png", bbox_inches="tight", pad_inches=0.02)
plt.close(fig)
print("ok")
