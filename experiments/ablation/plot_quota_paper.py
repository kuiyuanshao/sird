from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent / "simulations" / "LAPLACE_QUOTA"

coef = pd.read_csv(ROOT / "results_coefficients.csv")
assert len(coef) == 13200

cell_rows = []
for (st, mod, cov, meth), g in coef.groupby(["Setting", "Model", "Covariate", "Method"]):
    assert len(g) == 20
    truth = float(g["Truth"].iloc[0])
    b = g["Coeff"].to_numpy(dtype=float)
    se = g["SE"].to_numpy(dtype=float)
    mean_b = b.mean()
    emp_sd = b.std(ddof=1)
    cell_rows.append(
        dict(
            Setting=st,
            Model=mod,
            Covariate=cov,
            Method=meth,
            AbsBias=100.0 * abs(mean_b - truth) / abs(truth),
            RRMSE=100.0 * np.sqrt(np.mean((b - truth) ** 2)) / abs(truth),
            Mean_SE=se.mean(),
            Emp_SE=emp_sd,
            SE_ratio=se.mean() / emp_sd,
        )
    )
cells = pd.DataFrame(cell_rows)

summ = pd.read_csv(ROOT / "results_summary.csv")
chk = cells.merge(summ, on=["Setting", "Model", "Covariate", "Method"], suffixes=("_new", "_old"))
assert np.allclose(chk["SE_ratio_new"], chk["SE_ratio_old"], rtol=1e-6)
assert np.allclose(chk["AbsBias"], chk["MeanAbsBias"], rtol=1e-6)

ORDER = [
    "Bootstrap",
    "K_00512_KC_0000", "K_00512_KC_0128", "K_00512_KC_0256",
    "K_04096_KC_0000", "K_04096_KC_1024", "K_04096_KC_2048",
    "K_16384_KC_0000", "K_16384_KC_1024", "K_16384_KC_2048",
]

def geom_mean(vals, floor=None):
    arr = np.asarray(vals, dtype=float)
    if floor is not None:
        arr = np.maximum(arr, floor)
    return float(np.exp(np.mean(np.log(arr))))

MAIN_BLOCKS = [
    (
        "Dietary", "Continuous", "Dietary continuous", 2,
        cells[(cells.Setting == "NUTRITION") & (cells.Covariate == "ln_na_true")],
    ),
    (
        "Dietary", "Interaction", "Dietary interaction", 2,
        cells[(cells.Setting == "NUTRITION") & (cells.Covariate == "ln_na_true:c_age")],
    ),
    (
        "Survival", "Continuous", "Survival continuous", 8,
        cells[
            cells.Setting.isin(["SampleE", "SampleOE"])
            & cells.Covariate.isin(["HbA1c", "eGFR", "Insulin", "BMI"])
        ],
    ),
    (
        "Survival", "Categorical", "Survival categorical", 8,
        cells[
            cells.Setting.isin(["SampleE", "SampleOE"])
            & cells.Covariate.isin(["rs4506565 1", "rs4506565 2", "Smoke 2", "Smoke 3"])
        ],
    ),
    (
        "Survival", "Interaction", "Survival interaction", 2,
        cells[
            cells.Setting.isin(["SampleE", "SampleOE"])
            & (cells.Covariate == "Age:Insulin")
        ],
    ),
    (
        "VCCC", "Focal\ncontinuous", "VCCC focal continuous", 7,
        cells[
            (cells.Setting == "VCCC")
            & cells.Covariate.isin(["VL_COUNT_BSL_LOG_v", "CD4_COUNT_BSL_sqrt_v", "AGE_AT_MED_START_v"])
        ],
    ),
]

AUX_BLOCKS = [
    (
        "Dietary", "Discrete C_i", "Dietary discrete C_i", 10,
        cells[
            (cells.Setting == "NUTRITION")
            & cells.Covariate.isin(["high_chol", "usborn", "female", "bkg_pr", "bkg_o"])
        ],
    ),
    (
        "Survival", "Discrete C_i", "Survival discrete C_i", 12,
        cells[
            cells.Setting.isin(["SampleE", "SampleOE"])
            & cells.Covariate.isin(
                ["Insurance TRUE", "Race AFR", "Race AMR", "Race EAS", "Race SAS", "Sex TRUE"]
            )
        ],
    ),
]

def summarise_block(study, short_name, full_name, expected_n, sub):
    assert (sub.groupby("Method").size().loc[ORDER] == expected_n).all()
    t = (
        sub.groupby("Method")
        .agg(
            # The 0.05 floors match Section 4.2 of the paper.
            AbsBias=("AbsBias", lambda s: geom_mean(s, floor=0.05)),
            RRMSE=("RRMSE", lambda s: geom_mean(s, floor=0.05)),
            SE_ratio=("SE_ratio", geom_mean),
        )
        .loc[ORDER]
    )
    t["Study"] = study
    t["Block"] = full_name
    t["ShortBlock"] = short_name
    return t

main_tables = [summarise_block(*b) for b in MAIN_BLOCKS]
aux_tables = [summarise_block(*b) for b in AUX_BLOCKS]
all_out = pd.concat(main_tables + aux_tables).reset_index()
all_out.to_csv(ROOT / "quota_blocks_metrics.csv", index=False)

def build_latex_table(tables):
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\begin{threeparttable}",
        r"\caption{Subnetwork size ($k$) and condition quota ($k_C$) sensitivity across all three studies (SRS, 20 paired replicates, $m=20$). Entries are geometric means of absolute percentage bias and per-cell SE ratio within each main-table coefficient block.}",
        r"\label{tab:supp_quota_sensitivity}",
        r"\footnotesize\singlespacing\renewcommand{\arraystretch}{1.08}\setlength{\tabcolsep}{5.0pt}",
        r"\begin{tabular}{rr rr rr rr}",
        r"\toprule",
    ]
    row_meta = [
        ("Bootstrap", "--"),
        ("512", "0"), ("512", "128"), ("512", "256"),
        ("4,096", "0"), ("4,096", "1,024"), ("4,096", "2,048"),
        ("16,384", "0"), ("16,384", "1,024"), ("16,384", "2,048"),
    ]
    groups = [
        (tables[0:3], ["Dietary: continuous", "Dietary: interaction", "Survival: continuous"]),
        (tables[3:6], ["Survival: categorical", "Survival: interaction", "VCCC: focal continuous"]),
    ]
    for g_idx, (gtabs, gtitles) in enumerate(groups):
        if g_idx == 1:
            lines.append(r"\midrule")
        hdr = (
            r"$k$ & $k_C$ & "
            + " & ".join([rf"\multicolumn{{2}}{{c}}{{\textit{{{t}}}}}" for t in gtitles])
            + r" \\"
        )
        lines.append(hdr)
        lines.append(r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}")
        lines.append(
            r" & & $|$Bias$|$ (\%) & SE ratio & $|$Bias$|$ (\%) & SE ratio & $|$Bias$|$ (\%) & SE ratio \\"
        )
        lines.append(r"\midrule")
        for r_i, (k_str, kc_str) in enumerate(row_meta):
            m_key = ORDER[r_i]
            is_def = (m_key == "K_04096_KC_1024")
            vals = []
            for tab in gtabs:
                r = tab.loc[m_key]
                vals.extend([f"{r.AbsBias:.1f}", f"{r.SE_ratio:.2f}"])
            if is_def:
                prefix = rf"\textbf{{{k_str}}} & \textbf{{{kc_str}}}"
                vals = [rf"\textbf{{{v}}}" for v in vals]
            elif r_i == 0:
                prefix = r"\multicolumn{2}{l}{\texttt{SIRD-Boot}}"
            else:
                prefix = f"{k_str} & {kc_str}"
            lines.append(prefix + " & " + " & ".join(vals) + r" \\")
            if r_i in (0, 3, 6):
                lines.append(r"\cmidrule(lr){1-8}")
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{tablenotes}[flushleft]",
        r"\footnotesize",
        r"\item Note: $|$Bias$|$ uses the regression-coefficient scale matching main-article Tables~2--4 (log-hazard-ratio for survival Cox models; linear, log-odds, and log-hazard-ratio for VCCC). Bold marks the paper configuration ($k=4{,}096$, $k_C=1{,}024$). In VCCC, fixed-cohort resampling omits full-cohort sampling variance from the empirical standard deviation, so SE ratios exceed one even for \texttt{SIRD-Boot} (main-article Section~5).",
        r"\end{tablenotes}",
        r"\end{threeparttable}",
        r"\end{table}",
    ])
    return "\n".join(lines) + "\n"

(ROOT / "quota_sensitivity_table.tex").write_text(build_latex_table(main_tables), encoding="utf-8")

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.edgecolor": "#2C3E50",
    "axes.linewidth": 0.8,
})

COL_BOOT   = "#B87333"
COL_TEAL   = "#2A7B76"
COL_MINT0  = "#E2F1EF"
COL_MINT1  = "#95CAC4"
COL_MINT2  = "#56A59E"
COL_PLUM   = "#6C5B7B"
COL_BAND   = "#EEF4F8"
COL_GRID   = "#D9E0E7"
COL_REF    = "#475569"
COL_SPAN   = "#B8C4CF"
COL_DIV_IN = "#E5E7EB"
COL_DIV_ST = "#94A3B8"
COL_TEXT   = "#111827"

KC_STYLES = {
    0:    dict(marker="o", ms=5.0, mfc=COL_MINT0, mec=COL_TEAL,  mew=1.00, zorder=4.2),
    128:  dict(marker="^", ms=5.1, mfc=COL_MINT1, mec=COL_TEAL,  mew=0.65, zorder=4.5),
    256:  dict(marker="v", ms=5.1, mfc=COL_MINT2, mec="#1E5B57", mew=0.55, zorder=4.8),
    1024: dict(marker="D", ms=5.0, mfc=COL_TEAL,  mec="white",   mew=0.45, zorder=5.0),
    2048: dict(marker="s", ms=4.7, mfc=COL_PLUM,  mec="white",   mew=0.45, zorder=4.6),
}

INTRA_GAP = 1.60
STUDY_GAP = 2.25
SUB_STEP  = 1.00

n_blocks = len(main_tables)
block_centers = [0.0] * n_blocks
cur_bot = 0.0
for idx in range(n_blocks - 1, -1, -1):
    block_centers[idx] = cur_bot + SUB_STEP
    if idx > 0:
        same_study = MAIN_BLOCKS[idx][0] == MAIN_BLOCKS[idx - 1][0]
        cur_bot = cur_bot + 2.0 * SUB_STEP + (INTRA_GAP if same_study else STUDY_GAP)

y_min = -0.90
y_max = block_centers[0] + SUB_STEP + 0.90

study_divs = []
intra_divs = []
for idx in range(n_blocks - 1):
    y_upper_bot = block_centers[idx] - SUB_STEP
    y_lower_top = block_centers[idx + 1] + SUB_STEP
    mid_y = 0.5 * (y_upper_bot + y_lower_top)
    if MAIN_BLOCKS[idx][0] != MAIN_BLOCKS[idx + 1][0]:
        study_divs.append(mid_y)
    else:
        intra_divs.append(mid_y)
y_vccc_div = study_divs[1]

K_LEVELS = [
    ("512",    +SUB_STEP, [(0, "K_00512_KC_0000"), (128, "K_00512_KC_0128"), (256, "K_00512_KC_0256")]),
    ("4,096",   0.0,      [(0, "K_04096_KC_0000"), (1024, "K_04096_KC_1024"), (2048, "K_04096_KC_2048")]),
    ("16,384", -SUB_STEP, [(0, "K_16384_KC_0000"), (1024, "K_16384_KC_1024"), (2048, "K_16384_KC_2048")]),
]

# Drawn at the printed text width, so font sizes are final sizes.
fig, axes = plt.subplots(1, 2, figsize=(6.5, 5.0), sharey=True)
fig.subplots_adjust(left=0.275, right=0.985, top=0.875, bottom=0.105, wspace=0.14)

PANELS = [
    dict(
        col="SE_ratio",
        title="(a) SE ratio",
        xlabel="SE ratio",
        log=False,
        xlim=(0.22, 2.58),
        xticks=[0.5, 1.0, 1.5, 2.0, 2.5],
        xlabels=["0.5", "1.0", "1.5", "2.0", "2.5"],
        draw_unit_ref=True,
    ),
    dict(
        col="AbsBias",
        title="(b) |Bias| (%)",
        xlabel=r"Absolute percentage bias ($\log_{10}$ scale)",
        log=True,
        xlim=(1.3, 108.0),
        xticks=[2, 5, 10, 20, 50, 100],
        xlabels=["2", "5", "10", "20", "50", "100"],
        draw_unit_ref=False,
    ),
]

for p_idx, (ax, spec) in enumerate(zip(axes, PANELS)):
    if spec["log"]:
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())

    ax.set_xlim(*spec["xlim"])
    ax.set_ylim(y_min, y_max)
    ax.set_xticks(spec["xticks"])
    ax.set_xticklabels(spec["xlabels"], fontsize=8.2, color=COL_TEXT)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, which="major", color=COL_GRID, linewidth=0.55, zorder=0)
    ax.yaxis.grid(False)

    for yc in block_centers:
        ax.axhspan(yc - 0.47, yc + 0.47, color=COL_BAND, zorder=0.5, linewidth=0)

    for y_div in intra_divs:
        ax.axhline(y_div, color=COL_DIV_IN, linewidth=0.55, zorder=1)
    for y_div in study_divs:
        ax.axhline(y_div, color=COL_DIV_ST, linewidth=0.80, zorder=1)

    if spec["draw_unit_ref"]:
        ax.axvline(
            1.0, color=COL_REF, linestyle=(0, (5, 4)), linewidth=1.10, zorder=2,
        )

    col = spec["col"]
    for b_idx, (tab, yc) in enumerate(zip(main_tables, block_centers)):
        boot_val = float(tab.loc["Bootstrap", col])
        ax.plot(
            [boot_val, boot_val], [yc - 1.32, yc + 1.32],
            color=COL_BOOT, linewidth=1.80, solid_capstyle="butt", zorder=3,
        )

        for k_label, dy, kc_items in K_LEVELS:
            y_row = yc + dy
            vals = [float(tab.loc[mk, col]) for _, mk in kc_items]
            ax.plot(
                [min(vals), max(vals)], [y_row, y_row],
                color=COL_SPAN, linewidth=1.35, zorder=3.2,
            )
            for (kc_val, _), v in zip(kc_items, vals):
                ax.plot(v, y_row, linestyle="none", **KC_STYLES[kc_val])

    ax.set_title(spec["title"], fontsize=9.0, fontweight="bold", loc="left", pad=11, color=COL_TEXT)
    ax.set_xlabel(spec["xlabel"], fontsize=8.6, labelpad=5, color=COL_TEXT)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="x", length=3.0, width=0.65, color="#374151")
    ax.tick_params(axis="y", length=0)

ax0 = axes[0]
yticks, yticklabels, y_is_bold = [], [], []
for yc in block_centers:
    for k_label, dy, _ in K_LEVELS:
        yticks.append(yc + dy)
        yticklabels.append(k_label)
        y_is_bold.append(k_label == "4,096")

ax0.set_yticks(yticks)
ax0.set_yticklabels(yticklabels, fontsize=8.0, color=COL_TEXT)
ax0.tick_params(axis="y", length=0, pad=4)
for lbl, is_b in zip(ax0.get_yticklabels(), y_is_bold):
    if is_b:
        lbl.set_fontweight("bold")

trans_blend = ax0.get_yaxis_transform()
ax0.text(-0.095, y_max - 0.15, r"$k$", transform=trans_blend,
         ha="center", va="bottom", fontsize=9.0, style="italic", color=COL_TEXT)

for idx, (study, short_name, _, _, _) in enumerate(MAIN_BLOCKS):
    yc = block_centers[idx]
    ax0.text(
        -0.235, yc, short_name, transform=trans_blend,
        ha="right", va="center", fontsize=8.2, color=COL_TEXT, linespacing=1.08,
    )

study_spans = [
    ("Dietary",  0.5 * (block_centers[0] + block_centers[1])),
    ("Survival", 0.5 * (block_centers[2] + block_centers[4])),
    ("VCCC",     block_centers[5]),
]
for st_name, st_y in study_spans:
    ax0.text(
        -0.545, st_y, st_name, transform=trans_blend,
        ha="right", va="center", fontsize=8.6, fontweight="bold", color=COL_TEXT,
    )

for y_div in study_divs:
    ax0.plot(
        [-0.790, 0.0], [y_div, y_div],
        transform=trans_blend, color=COL_DIV_ST, linewidth=0.75, clip_on=False,
    )

def _kc_handle(kc_val, label):
    st = KC_STYLES[kc_val]
    return Line2D([0], [0], marker=st["marker"], ms=st["ms"] + 0.2, ls="none",
                  mfc=st["mfc"], mec=st["mec"], mew=st["mew"], label=label)

legend_handles = [
    Line2D([0], [0], color=COL_BOOT, marker="|", ms=9.5, mew=1.85, ls="none", label="SIRD-Boot"),
    _kc_handle(0,    r"$k_C = 0$"),
    _kc_handle(128,  r"$k_C = 128$"),
    _kc_handle(256,  r"$k_C = 256$"),
    _kc_handle(1024, r"$k_C = 1{,}024$"),
    _kc_handle(2048, r"$k_C = 2{,}048$"),
]
fig.legend(
    handles=legend_handles,
    loc="upper center",
    bbox_to_anchor=(0.51, 0.985),
    ncol=6,
    frameon=False,
    fontsize=8.2,
    handlelength=1.15,
    handletextpad=0.35,
    columnspacing=1.0,
)

fig.savefig(ROOT / "quota_sensitivity.pdf")
fig.savefig(r"F:\sird-tex\figures\quota_sensitivity.pdf")
fig.savefig(ROOT / "quota_sensitivity.png", dpi=240)
plt.close(fig)

print("Saved:")
print(" ", ROOT / "quota_sensitivity.pdf")
print(" ", ROOT / "quota_sensitivity.png")
print(" ", ROOT / "quota_blocks_metrics.csv")
print(" ", ROOT / "quota_sensitivity_table.tex")
