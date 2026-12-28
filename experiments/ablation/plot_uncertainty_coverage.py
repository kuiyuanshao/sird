from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#2C3E50",
    "axes.linewidth": 0.9,
})

COLORS = {
    "Single fit": "#98A6B8",
    "Bootstrap":  "#244C66",
    "Laplace":    "#2A7B76",
    "MC-dropout": "#B87333",
    "SWAG":       "#6C5B7B",
}

FIG_DIR = Path(r"F:\sird-tex\figures")

# Drawn at the printed text width, so font sizes are final sizes.
fig, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(6.5, 3.2), dpi=300,
    gridspec_kw={"width_ratios": [1.5, 1.0], "wspace": 0.36}
)
fig.subplots_adjust(left=0.085, right=0.985, top=0.80, bottom=0.185)

# Panel (a): Empirical 95% coverage in survival SampleE (SRS, S=500, m=5)
groups = [
    "Continuous\nphase two",
    "Categorical\nphase two",
    "Age\u2013by\u2013insulin\ninteraction",
]
methods_a = ["Single fit", "Bootstrap", "Laplace", "MC-dropout", "SWAG"]
# Copied from Supplementary Tables S17 and S18; update by hand after a rerun.
cov_vals = {
    "Single fit": [0.704, 0.922, 0.036],
    "Bootstrap":  [0.840, 0.968, 0.104],
    "Laplace":    [0.840, 0.945, 0.044],
    "MC-dropout": [0.430, 0.980, 0.188],
    "SWAG":       [0.442, 0.960, 0.286],
}

x = np.arange(len(groups))
bar_w = 0.155
offsets = (np.arange(len(methods_a)) - 2.0) * (bar_w + 0.008)

ax1.yaxis.grid(True, color="#D9E0E7", linewidth=0.65, zorder=0)
ax1.set_axisbelow(True)
ax1.axhline(0.95, color="#34495E", linestyle=(0, (5, 4)), linewidth=1.1, zorder=2)
ax1.text(2.42, 0.968, "0.95", ha="right", va="bottom", fontsize=8.2, color="#2C3E50")

for idx, m in enumerate(methods_a):
    vals = cov_vals[m]
    bars = ax1.bar(x + offsets[idx], vals, width=bar_w, color=COLORS[m], edgecolor="none", zorder=3)
    fw = "bold" if m in ("Bootstrap", "Laplace") else "normal"
    for b, v in zip(bars, vals):
        cx = b.get_x() + b.get_width() / 2
        ax1.text(cx, v + 0.022, f"{v:.3f}", ha="center", va="bottom", rotation=90,
                 fontsize=8.0, fontweight=fw, color="#1F2D3D", zorder=4,
                 bbox=dict(facecolor="white", edgecolor="none", pad=0.3))

ax1.set_xticks(x)
ax1.set_xticklabels(groups, fontsize=8.4, color="#111827")
ax1.set_ylim(0, 1.24)
ax1.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax1.tick_params(axis="y", labelsize=8.2, colors="#111827")
ax1.tick_params(axis="x", length=0, pad=6)
ax1.set_ylabel("Empirical 95% CI coverage", fontsize=8.8, labelpad=5, color="#111827")
ax1.set_title("(a) Coverage in survival SampleE",
              loc="left", fontsize=9.0, fontweight="bold", pad=8, color="#000000")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# Panel (b): Median between-imputation variance B vs single fit (log10)
models_b = ["Gaussian\n(dietary)", "Logistic\n(dietary)", "Cox\n(survival)"]
methods_b = ["Bootstrap", "Laplace", "MC-dropout", "SWAG"]
bm_vals = {
    "Bootstrap":  [213.79, 146.76, 4.175],
    "Laplace":    [402.79, 115.61, 9.577],
    "MC-dropout": [ 16.27,   2.24, 1.095],
    "SWAG":       [  2.77,   3.78, 0.809],
}
bm_labels = {
    "Bootstrap":  ["214\u00d7", "147\u00d7",  "4\u00d7"],
    "Laplace":    ["403\u00d7", "116\u00d7", "10\u00d7"],
    "MC-dropout": [ "16\u00d7",   "2\u00d7",  "1\u00d7"],
    "SWAG":       [  "3\u00d7",   "4\u00d7",  "1\u00d7"],
}

y_centers = np.array([2.0, 1.0, 0.0])
hbar = 0.178
y_offsets = np.array([1.5, 0.5, -0.5, -1.5]) * (hbar + 0.012)

ax2.set_xscale("log")
ax2.xaxis.grid(True, which="major", color="#D9E0E7", linewidth=0.65, zorder=0)
ax2.set_axisbelow(True)

for idx, m in enumerate(methods_b):
    vals = bm_vals[m]
    lbls = bm_labels[m]
    fw = "bold" if m in ("Bootstrap", "Laplace") else "normal"
    for yc, v, lbl in zip(y_centers, vals, lbls):
        y_pos = yc + y_offsets[idx]
        ax2.barh(y_pos, max(v - 1.0, 0.08), left=1.0, height=hbar,
                 color=COLORS[m], edgecolor="none", zorder=3)
        ax2.text(max(v, 1.09) * 1.16, y_pos, lbl,
                 ha="left", va="center", fontsize=8.2, fontweight=fw,
                 color="#1F2D3D", zorder=4)

ax2.set_yticks(y_centers)
ax2.set_yticklabels(models_b, fontsize=8.4, color="#111827")
ax2.tick_params(axis="y", length=0, pad=6)
ax2.set_xlim(1.0, 2200.0)
ax2.set_xticks([1, 10, 100, 1000])
ax2.set_xticklabels(["1\u00d7", "10\u00d7", "100\u00d7", "1,000\u00d7"], fontsize=8.2, color="#111827")
ax2.xaxis.set_minor_locator(mpl.ticker.NullLocator())
ax2.set_ylim(-0.52, 2.52)
ax2.set_xlabel(r"Median multiple of single-fit $B$ ($\log_{10}$)", fontsize=8.6, labelpad=5, color="#111827")
ax2.set_title("(b) Variance $B$ vs single fit",
              loc="left", fontsize=9.0, fontweight="bold", pad=8, color="#000000")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

handles = [Patch(facecolor=COLORS[m], edgecolor="none", label=m) for m in methods_a]
fig.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(0.52, 0.985),
    ncol=5,
    frameon=False,
    fontsize=8.6,
    handlelength=1.45,
    handletextpad=0.45,
    columnspacing=1.55,
)

fig.savefig(FIG_DIR / "uncertainty_coverage.pdf")
plt.close(fig)
print("Saved:", FIG_DIR / "uncertainty_coverage.pdf")
