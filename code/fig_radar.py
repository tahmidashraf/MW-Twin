"""Fig. 4: radar view of the main clinical result, one radar per configuration (5) for TIR and TBR (2 rows),
and the attack-free cost table (tab_cost.tex)."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as fs

fs.setup()
CONF = ["C0", "C1", "C2", "C3", "C4"]
SCEN = ["none", "fab", "replay", "sybil", "insider_bias", "insider_drift"]
d = pd.read_csv("../results/main.csv")
d["cohort"] = d.name.str.split("#").str[0]
m = d.groupby(["attack", "config"])[["tir", "tbr70"]].mean()

SHORT = {"none": "Free", "fab": "Fab.", "replay": "Replay", "sybil": "Sybil",
         "insider_bias": "Bias", "insider_drift": "Drift"}
ang = np.linspace(0, 2 * np.pi, len(SCEN), endpoint=False)
ang_c = np.concatenate([ang, ang[:1]])
ROWS = (("tir", "TIR 70–180 mg/dL (%)", (40, 100), [60, 80, 100]),
        ("tbr70", "TBR <70 mg/dL (%)", (0, 35), [10, 20, 30]))
fig, axs = plt.subplots(2, 5, figsize=(fs.TEXTWIDTH_IN, 3.35), subplot_kw=dict(polar=True))
for r, (met, rlab, lim, ticks) in enumerate(ROWS):
    ref = np.array([m.loc[(a, "C0"), met] for a in SCEN])
    ref = np.concatenate([ref, ref[:1]])
    for k, c in enumerate(CONF):
        ax = axs[r, k]
        v = np.array([m.loc[(a, c), met] for a in SCEN])
        v = np.concatenate([v, v[:1]])
        if c != "C0":
            ax.plot(ang_c, ref, color=fs.COL["C0"], lw=0.9, ls="--", zorder=2)
        ax.fill(ang_c, v, color=fs.COL[c], alpha=0.25, zorder=3)
        ax.plot(ang_c, v, color=fs.COL[c], lw=1.4, marker="o", ms=2.2, zorder=4)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(ang)
        ax.set_xticklabels([SHORT[a] for a in SCEN], fontsize=7.5)
        ax.tick_params(axis="x", pad=1)
        ax.set_ylim(*lim)
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(t) for t in ticks] if k == 0 else [], fontsize=6.5, color="black")
        ax.set_rlabel_position(210)
        ax.grid(True, color="black", lw=0.3)
        ax.spines["polar"].set_color("black")
        ax.spines["polar"].set_linewidth(0.6)
        panel = "abcdefghij"[r * 5 + k]
        ax.set_title(f"({panel}) {c}", fontsize=9, fontweight="bold", pad=11)
    fig.text(0.004, 0.76 - 0.45 * r, rlab, rotation=90, ha="left", va="center", fontsize=9)
handles = [Line2D([], [], color=fs.COL[c], lw=1.4, marker="o", ms=2.5, label=f"{c}: {fs.LABEL[c]}") for c in CONF]
handles.append(Line2D([], [], color=fs.COL["C0"], lw=0.9, ls="--", label="C0 for reference"))
fig.tight_layout(rect=(0.025, 0, 1, 1), w_pad=0.4, h_pad=1.4)
fs.top_legend(fig, handles, ncol=3, y=1.02)
fs.save(fig, "../out/figs/fig4_radar")

# ---------------------------------------------------------------- attack-free cost table
none = d[d.attack == "none"]
rows = []
for c in CONF:
    x = none[none.config == c]
    cells = []
    for met in ("tir", "tbr70"):
        for co in ("adolescent", "adult", "child"):
            cells.append(f"{x[x.cohort == co][met].mean():.1f}")
    cells.append(f"{x.n_alarm.mean():.2f}")
    cells.append(f"{(x.n_alarm > 0).mean() * 100:.0f}")
    cells.append(f"{x.n_quar_honest.mean():.2f}")
    rows.append(f"{c} & " + " & ".join(cells) + r" \\")
tab = r"""\begin{table}[pos=!htbp]
\caption{Cost of each configuration on attack-free days.}\label{tab:cost}
\centering\small
\begin{tabular*}{\tblwidth}{@{\extracolsep{\fill}}lccccccccc@{}}
\toprule
 & \multicolumn{3}{c}{TIR (\%)} & \multicolumn{3}{c}{TBR$_{<70}$ (\%)} & Alarms & Runs with & Honest \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Config. & Adol. & Adult & Child & Adol. & Adult & Child & per day & alarm (\%) & quarantined \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular*}

\vspace{2pt}
\begin{minipage}{\tblwidth}\footnotesize
Values are means over the 20 runs of each age group (TIR, TBR) or over all 60 attack-free runs (alarms, quarantines). Adol.: adolescents.
\end{minipage}
\end{table}
"""
open("../out/tab_cost.tex", "w", encoding="utf-8").write(tab)
print("radar and cost table written")
