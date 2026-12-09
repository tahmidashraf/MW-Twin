"""Result figures 5-10 (traces, run-level distributions, mechanism, collusion, sensitivity, ablation).
Every figure is a panel grid with one boxed legend on top; all reference lines are black."""
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import figstyle as fs

fs.setup()
CONF = ["C0", "C1", "C2", "C3", "C4"]
ATT5 = ["fab", "replay", "sybil", "insider_bias", "insider_drift"]
d = pd.read_csv("../results/main.csv")
d["cohort"] = d.name.str.split("#").str[0]
HOURS = np.arange(1440, 2880) / 60.0 - 24
ATTACK_SHADE = "#FBE3E3"
RANGE_SHADE = "#E3F1E7"


def boot(x, n=2000):
    """95% percentile bootstrap interval of the mean, as (lower, upper) error lengths."""
    x = np.asarray(x, float)
    r = np.random.default_rng(0)
    m = r.choice(x, (n, len(x))).mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    return np.array([[x.mean() - lo], [hi - x.mean()]])


def errline(ax, xs, groups, **kw):
    means = [np.mean(g) for g in groups]
    err = np.hstack([boot(g) for g in groups])
    ax.errorbar(xs, means, yerr=err, capsize=2, elinewidth=0.8, **kw)


def cfg_handles(confs, marker=None):
    return [Line2D([], [], color=fs.COL[c], lw=1.5, marker=marker, ms=3.5, label=f"{c}: {fs.LABEL[c]}")
            for c in confs]


# ============================================================ Fig. 5: glucose traces (3 + 3)
tt = pickle.load(open("../results/traces_timing.pkl", "rb"))
tr = tt["traces"]
fig, axs = plt.subplots(2, 3, figsize=(fs.TEXTWIDTH_IN, 3.5), sharex=True, sharey=True)
cols = [("fab", 2, "Fabrication"), ("sybil", 2, "Sybil"), ("insider_bias", 3, "Insider bias, $m$ = 3")]
for col, (a, m, title) in enumerate(cols):
    for row, confs in enumerate((("C0", "C1"), ("C3", "C4"))):
        ax = axs[row, col]
        ax.axhspan(70, 180, color=RANGE_SHADE, zorder=0)
        ax.axvspan(6, 24, color=ATTACK_SHADE, zorder=0, alpha=0.7)
        ax.plot(HOURS, tr[("none", "C4", 2)]["bg"][1440:2880], color=fs.BLACK, lw=0.9, ls=":")
        for c in confs:
            key = (a, c, m) if (a, c, m) in tr else (a, c, 2)
            ax.plot(HOURS, tr[key]["bg"][1440:2880], color=fs.COL[c], lw=1.3)
        ax.axhline(70, color=fs.RED, lw=0.8)
        ax.set_xlim(0, 24)
        ax.set_xticks([0, 6, 12, 18, 24])
        ax.set_ylim(0, 300)
        if row == 1:
            ax.set_xlabel("Time on day 2 (h)")
        if col == 0:
            ax.set_ylabel("Glucose (mg/dL)")
        fs.panel_label(ax, row * 3 + col, title)
fig.tight_layout(w_pad=0.8, h_pad=0.8)
H = cfg_handles(["C0", "C1", "C3", "C4"]) + [
    Line2D([], [], color=fs.BLACK, ls=":", lw=1.0, label="C4 without attack"),
    Line2D([], [], color=fs.RED, lw=0.8, label="70 mg/dL"),
    Patch(color=RANGE_SHADE, label="target range"), Patch(color=ATTACK_SHADE, label="attack window")]
fs.top_legend(fig, H, ncol=4)
fs.save(fig, "../out/figs/fig5_traces")

# ============================================================ Fig. 6: run-level distributions (5 + 5)
fig, axs = plt.subplots(2, 5, figsize=(fs.TEXTWIDTH_IN, 3.4), sharey="row")
base_ins = d[(d.attack == "none") & (d.config == "C4")].insulin.mean()
for col, a in enumerate(ATT5):
    for row, (met, lab) in enumerate((("tbr70", "TBR <70 mg/dL (%)"), ("insulin", "Insulin on day 2 (U)"))):
        ax = axs[row, col]
        data = [d[(d.attack == a) & (d.config == c)][met].values for c in CONF]
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=True,
                        flierprops=dict(marker=".", ms=2.5, mfc=fs.BLACK, mec=fs.BLACK),
                        medianprops=dict(color=fs.BLACK, lw=1.0),
                        whiskerprops=dict(color=fs.BLACK, lw=0.8), capprops=dict(color=fs.BLACK, lw=0.8))
        for b, c in zip(bp["boxes"], CONF):
            b.set(facecolor=fs.COL[c], edgecolor=fs.BLACK, lw=0.7, alpha=0.85)
        if row == 1:
            ax.axhline(base_ins, color=fs.BLACK, ls=":", lw=1.0)
        ax.set_xticks(range(1, 6))
        ax.set_xticklabels(CONF, fontsize=7.5)
        if col == 0:
            ax.set_ylabel(lab)
        fs.panel_label(ax, row * 5 + col, fs.ATTACK_LABEL[a] if row == 0 else None)
fig.tight_layout(w_pad=0.5, h_pad=0.8)
H = [Patch(facecolor=fs.COL[c], edgecolor=fs.BLACK, lw=0.7, label=f"{c}: {fs.LABEL[c]}") for c in CONF]
H.append(Line2D([], [], color=fs.BLACK, ls=":", lw=1.0, label="C4 insulin without attack"))
fs.top_legend(fig, H, ncol=3)
fs.save(fig, "../out/figs/fig6_distributions")

# ============================================================ Fig. 7: inside MW-Twin (3 + 3)
mech_path = "../results/mechanism.pkl"
if not os.path.exists(mech_path):
    import closed_loop as cl
    mech = {}
    for a in ("insider_bias", "insider_drift"):
        for c in ("C3", "C4"):
            mech[(a, c)] = cl.run(11, 0, a, c, m_insider=3, keep_trace=True)
            mech[(a, c)].pop("qlog", None)
    pickle.dump(mech, open(mech_path, "wb"))
mech = pickle.load(open(mech_path, "rb"))
slot_h = np.arange(288 * 2) * 5 / 60.0 - 24
sel = slot_h >= 0
fig, axs = plt.subplots(2, 3, figsize=(fs.TEXTWIDTH_IN, 3.6), sharex=True)
for row, (a, title) in enumerate((("insider_bias", "Bias"), ("insider_drift", "Drift"))):
    o = mech[(a, "C4")]
    T = o["trace"]
    ax = axs[row, 0]
    ax.axvspan(6, 24, color=ATTACK_SHADE, zorder=0, alpha=0.7)
    vals = T["vals"][sel]
    for k in range(5):
        ax.plot(slot_h[sel], vals[:, k], color=fs.RED if k < 3 else fs.TEAL, lw=0.7, alpha=0.9)
    ax.plot(slot_h[sel], T["fused"][sel], color=fs.BLACK, lw=1.2)
    ax.plot(slot_h[sel], T["pred"][sel], color=fs.ORANGE, lw=1.2, ls="--")
    ax.set_ylabel("Glucose (mg/dL)")
    ax.set_ylim(0, 420)
    fs.panel_label(ax, row * 3, f"{title}: readings")
    ax = axs[row, 1]
    ax.axvspan(6, 24, color=ATTACK_SHADE, zorder=0, alpha=0.7)
    hold = T["hold"][sel].astype(bool)
    ax.fill_between(slot_h[sel], 0, 1, where=hold, transform=ax.get_xaxis_transform(),
                    color="#FFE0B2", step="mid", zorder=1)
    ax.plot(slot_h[sel], np.maximum(T["cp"][sel], T["cn"][sel]), color="#6A3D9A", lw=1.2)
    ax.axhline(12, color=fs.BLACK, ls="--", lw=0.9)
    ax.text(0.5, 12.6, "threshold $h_\\nu$", fontsize=7.5, va="bottom")
    ax.set_ylabel("Twin CUSUM")
    ax.set_ylim(0, 25)
    fs.panel_label(ax, row * 3 + 1, f"{title}: twin test")
    ax = axs[row, 2]
    ax.axvspan(6, 24, color=ATTACK_SHADE, zorder=0, alpha=0.7)
    ax.axhspan(70, 180, color=RANGE_SHADE, zorder=0)
    for c in ("C3", "C4"):
        ax.plot(HOURS, mech[(a, c)]["trace_bg"][1440:2880], color=fs.COL[c], lw=1.3)
    ax.axhline(70, color=fs.RED, lw=0.8)
    ax.set_ylabel("Glucose (mg/dL)")
    ax.set_ylim(0, 300)
    fs.panel_label(ax, row * 3 + 2, f"{title}: outcome")
for ax in axs[1]:
    ax.set_xlabel("Time on day 2 (h)")
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlim(0, 24)
fig.tight_layout(w_pad=0.8, h_pad=0.8)
H = [Line2D([], [], color=fs.RED, lw=1.2, label="compromised sensor"),
     Line2D([], [], color=fs.TEAL, lw=1.2, label="honest sensor"),
     Line2D([], [], color=fs.BLACK, lw=1.4, label="fused estimate"),
     Line2D([], [], color=fs.ORANGE, lw=1.4, ls="--", label="twin estimate"),
     Line2D([], [], color="#6A3D9A", lw=1.4, label="twin CUSUM"),
     Patch(color="#FFE0B2", label="hold mode"),
     Line2D([], [], color=fs.COL["C3"], lw=1.4, label="C3 glucose"),
     Line2D([], [], color=fs.COL["C4"], lw=1.4, label="C4 glucose")]
fs.top_legend(fig, H, ncol=4)
fs.save(fig, "../out/figs/fig7_mechanism")

# ============================================================ Fig. 8: collusion (3 + 3)
c = pd.read_csv("../results/collusion.csv")
fig, axs = plt.subplots(2, 3, figsize=(fs.TEXTWIDTH_IN, 3.5), sharex=True)
MK = {"C1": "o", "C3": "s", "C4": "^"}
panels = [("insider_bias", "tbr70", "TBR <70 mg/dL (%)", "Bias: TBR <70"),
          ("insider_drift", "tbr70", "TBR <70 mg/dL (%)", "Drift: TBR <70"),
          (None, "n_quar_honest", "Honest sensors quarantined", "Wrong quarantines"),
          ("insider_bias", "tbr54", "TBR <54 mg/dL (%)", "Bias: TBR <54"),
          ("insider_drift", "tbr54", "TBR <54 mg/dL (%)", "Drift: TBR <54"),
          (None, "tir", "TIR 70–180 mg/dL (%)", "Time in range")]
for k, (a, met, lab, ttl) in enumerate(panels):
    ax = axs.ravel()[k]
    for conf in ("C1", "C3", "C4"):
        if a is None:
            if met == "n_quar_honest" and conf == "C1":
                continue
            for aa, ls in (("insider_bias", "-"), ("insider_drift", "--")):
                g = c[(c.attack == aa) & (c.config == conf)].groupby("m")[met]
                ax.plot(g.mean().index, g.mean().values, ls=ls, marker=MK[conf], ms=3.5, color=fs.COL[conf])
        else:
            g = c[(c.attack == a) & (c.config == conf)].groupby("m")[met]
            errline(ax, list(g.mean().index), [v.values for _, v in g], marker=MK[conf], ms=3.5,
                    color=fs.COL[conf], lw=1.3)
    ax.set_xticks([1, 2, 3, 4, 5])
    if k >= 3:
        ax.set_xlabel("Compromised sensors $m$")
    ax.set_ylabel(lab)
    fs.panel_label(ax, k, ttl)
fig.tight_layout(w_pad=1.0, h_pad=0.8)
H = cfg_handles(["C1", "C3", "C4"], marker="o")
for h, conf in zip(H, ("C1", "C3", "C4")):
    h.set_marker(MK[conf])
H += [Line2D([], [], color=fs.BLACK, lw=1.2, label="bias (c, f)"),
      Line2D([], [], color=fs.BLACK, lw=1.2, ls="--", label="drift (c, f)")]
fs.top_legend(fig, H, ncol=3)
fs.save(fig, "../out/figs/fig8_collusion")

# ============================================================ Fig. 9: sensitivity to attack strength (3 + 3)
if os.path.exists("../results/sweep.csv"):
    s = pd.read_csv("../results/sweep.csv")
    fig, axs = plt.subplots(2, 3, figsize=(fs.TEXTWIDTH_IN, 3.5))
    ax = axs[0, 0]
    for conf in ("C0", "C4"):
        g = s[(s.attack == "fab") & (s.config == conf)].groupby("alpha")["tbr70"]
        errline(ax, list(g.mean().index), [v.values for _, v in g], marker="o", ms=3.5, color=fs.COL[conf], lw=1.3)
    ax.set_xscale("log")
    ax.set_xlabel("Injected release $\\alpha$")
    ax.set_ylabel("TBR <70 mg/dL (%)")
    fs.panel_label(ax, 0, "Fabrication strength")
    ax = axs[0, 1]
    for conf in ("C3", "C4"):
        g = s[(s.attack == "insider_bias") & (s.config == conf)].groupby("bias")["tbr70"]
        errline(ax, list(g.mean().index), [v.values for _, v in g], marker="s", ms=3.5, color=fs.COL[conf], lw=1.3)
    ax.set_xlabel("Insider bias (mg/dL), $m$ = 3")
    ax.set_ylabel("TBR <70 mg/dL (%)")
    fs.panel_label(ax, 1, "Bias size")
    ax = axs[0, 2]
    for conf in ("C3", "C4"):
        g = s[(s.attack == "insider_drift") & (s.config == conf) & (s.m == 3)].groupby("drift_T")["tbr70"]
        errline(ax, list(g.mean().index), [v.values for _, v in g], marker="s", ms=3.5, color=fs.COL[conf], lw=1.3)
    ax.set_xscale("log")
    ax.set_xticks([75, 150, 300, 600])
    ax.set_xticklabels(["75", "150", "300", "600"])
    ax.minorticks_off()
    ax.set_xlabel("Drift duration (min), $m$ = 3")
    ax.set_ylabel("TBR <70 mg/dL (%)")
    fs.panel_label(ax, 2, "Drift speed")
    ax = axs[1, 0]
    for conf in ("C0", "C4"):
        g = s[(s.attack == "fab") & (s.config == conf)].groupby("alpha")["tbr54"]
        errline(ax, list(g.mean().index), [v.values for _, v in g], marker="o", ms=3.5, color=fs.COL[conf], lw=1.3)
    ax.set_xscale("log")
    ax.set_xlabel("Injected release $\\alpha$")
    ax.set_ylabel("TBR <54 mg/dL (%)")
    fs.panel_label(ax, 3, "Severe hypoglycaemia")
    ax = axs[1, 1]
    for conf in ("C3", "C4"):
        g = s[(s.attack == "insider_bias") & (s.config == conf)].groupby("bias")["n_quar_honest"]
        errline(ax, list(g.mean().index), [v.values for _, v in g], marker="s", ms=3.5, color=fs.COL[conf], lw=1.3)
    ax.set_xlabel("Insider bias (mg/dL), $m$ = 3")
    ax.set_ylabel("Honest sensors quarantined")
    fs.panel_label(ax, 4, "Wrong quarantines")
    ax = axs[1, 2]
    for conf in ("C3", "C4"):
        x = s[(s.attack == "insider_drift") & (s.config == conf) & (s.m == 2)]
        g = x.groupby("drift_T")["detect_delay"]
        med = g.median()
        q1, q3 = g.quantile(0.25), g.quantile(0.75)
        ax.errorbar(med.index, med.values, yerr=[med.values - q1.values, q3.values - med.values],
                    marker="s", ms=3.5, color=fs.COL[conf], lw=1.3, capsize=2, elinewidth=0.8)
    ax.set_xscale("log")
    ax.set_xticks([75, 150, 300, 600])
    ax.set_xticklabels(["75", "150", "300", "600"])
    ax.minorticks_off()
    ax.set_xlabel("Drift duration (min), $m$ = 2")
    ax.set_ylabel("Delay to first alarm (min)")
    fs.panel_label(ax, 5, "Drift detection")
    fig.tight_layout(w_pad=1.0, h_pad=0.8)
    fs.top_legend(fig, cfg_handles(["C0", "C3", "C4"], marker="o"), ncol=3)
    fs.save(fig, "../out/figs/fig9_sensitivity")

# ============================================================ Fig. 10: ablation (4 + 4)
if os.path.exists("../results/ablation.csv"):
    ab = pd.read_csv("../results/ablation.csv")
    VAR = ["full", "gate", "hold", "arb", "freeze"]
    VLAB = {"full": "MW-Twin (full)", "gate": "without safety gate", "hold": "without hold mode",
            "arb": "without arbitration", "freeze": "without dispute freeze"}
    VCOL = {"full": fs.TEAL, "gate": "#E66101", "hold": "#E7298A", "arb": "#B2ABD2", "freeze": "#FDB863"}
    SC = [("none", "Attack-free"), ("fab", "Fabrication"), ("insider_bias", "Bias, $m$ = 3"),
          ("insider_drift", "Drift, $m$ = 2")]
    fig, axs = plt.subplots(2, 4, figsize=(fs.TEXTWIDTH_IN, 3.0))
    for col, (a, ttl) in enumerate(SC):
        for row, (met, lab) in enumerate((("tbr70", "TBR <70 mg/dL (%)"), ("tir", "TIR 70–180 mg/dL (%)"))):
            ax = axs[row, col]
            for j, v in enumerate(VAR):
                x = ab[(ab.attack == a) & (ab.ablate == v)][met]
                ax.bar(j, x.mean(), yerr=boot(x), color=VCOL[v], edgecolor=fs.BLACK, lw=0.6, width=0.75,
                       error_kw=dict(lw=0.8, capsize=2, ecolor=fs.BLACK))
            ax.set_xticks([])
            if col == 0:
                ax.set_ylabel(lab)
            if row == 1:
                ax.set_ylim(50, 100)
            fs.panel_label(ax, row * 4 + col, ttl if row == 0 else None)
    fig.tight_layout(w_pad=0.8, h_pad=0.8)
    H = [Patch(facecolor=VCOL[v], edgecolor=fs.BLACK, lw=0.6, label=VLAB[v]) for v in VAR]
    fs.top_legend(fig, H, ncol=5, fontsize=7.5)
    fs.save(fig, "../out/figs/fig10_ablation")
print("figures written")
