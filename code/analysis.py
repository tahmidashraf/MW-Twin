"""Summary statistics, Wilcoxon tests and LaTeX tables from results/main.csv and collusion.csv."""
import json
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

d = pd.read_csv("../results/main.csv")
assert "error" not in d or d["error"].isna().all(), d[d["error"].notna()]
CONF = ["C0", "C1", "C2", "C3", "C4"]
ATT = ["none", "fab", "replay", "sybil", "insider_bias", "insider_drift"]
NAME = {"none": "Attack-free", "fab": "Fabrication", "replay": "Replay", "sybil": "Sybil",
        "insider_bias": "Insider bias", "insider_drift": "Insider drift"}
stats = {}


def ms(x):
    return f"{np.mean(x):.1f} $\\pm$ {np.std(x, ddof=1):.1f}"


def pfmt(p):
    if not np.isfinite(p):
        return "--"            # all paired differences are zero
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


# ---------------------------------------------------------------- clinical table
rows = []
for a in ATT:
    sub = d[d.attack == a]
    for metric, lab in (("tir", "TIR"), ("tbr70", "TBR$_{<70}$"), ("tbr54", "TBR$_{<54}$")):
        piv = sub.pivot_table(index=["pid", "seed"], columns="config", values=metric)
        cells = [ms(piv[c]) for c in CONF]
        try:
            p = wilcoxon(piv["C4"], piv["C0"]).pvalue
        except ValueError:
            p = 1.0
        try:
            p3 = wilcoxon(piv["C4"], piv["C3"]).pvalue
        except ValueError:
            p3 = 1.0
        rows.append((NAME[a], lab, cells, pfmt(p), pfmt(p3)))
        for c in CONF:
            stats[f"{a}|{c}|{metric}"] = [float(piv[c].mean()), float(piv[c].std(ddof=1))]
        stats[f"{a}|p_C4_C0|{metric}"] = float(p)
        stats[f"{a}|p_C4_C3|{metric}"] = float(p3)

with open("../out/tab_clinical.tex", "w") as f:
    f.write("\\begin{table}[pos=!htbp]\n\\caption{Clinical outcomes on day 2 for every attack and configuration.}\\label{tab:clinical}\n"
            "\\centering\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}llccccccc@{}}\n\\toprule\n"
            "Attack & Metric & C0 & C1 & C2 & C3 & C4 & $p$ (C4--C0) & $p$ (C4--C3) \\\\\n\\midrule\n")
    last = None
    for (a, lab, cells, p, p3) in rows:
        if last is not None and a != last:
            f.write("\\addlinespace\n")
        f.write(f"{a if a != last else ''} & {lab} & " + " & ".join(cells) + f" & {p} & {p3} \\\\\n")
        last = a
    f.write("\\bottomrule\n\\end{tabular*}\n\n\\vspace{2pt}\n\\begin{minipage}{\\tblwidth}\\footnotesize\nMean $\\pm$ standard deviation (SD) over 60 runs (30 subjects $\\times$ 2 seeds); TIR and TBR in \\% of time on day 2. $p$: two-sided Wilcoxon signed-rank test on the paired runs; --: all paired differences are zero. Insider attacks use $m=2$ compromised sensors.\n\\end{minipage}\n\\end{table}\n")

# ---------------------------------------------------------------- security table
sec = []
for a in ATT:
    for c in CONF:
        s = d[(d.attack == a) & (d.config == c)]
        inj = s.inj_frames.sum()
        acc = s.inj_accepted.sum() / inj if inj else np.nan
        det = s.detect_delay.notna().mean() if a != "none" else np.nan
        dly = s.detect_delay.median() if a != "none" else np.nan
        fa = s.n_alarm.mean() if a == "none" else np.nan
        hq = s.n_quar_honest.mean()
        hr = s.honest_rejected.sum() / max(1, s.honest_frames.sum())
        sec.append(dict(attack=a, config=c, acc=acc, det=det, dly=dly, fa=fa, hq=hq, hr=hr,
                        far_runs=s.false_alarm.mean() if a == "none" else np.nan))
sec = pd.DataFrame(sec)
sec.to_csv("../results/security_summary.csv", index=False)
stats["security"] = sec.to_dict(orient="records")

with open("../out/tab_security.tex", "w") as f:
    # compact layout: one row per attack
    f.write("\\begin{table}[pos=!htbp]\n\\caption{Link security and detection outcomes for every attack and configuration.}\\label{tab:security}\n"
            "\\centering\\footnotesize\n\\setlength{\\tabcolsep}{3pt}\n"
            "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lccccccc@{}}\n\\toprule\n"
            " & \\multicolumn{2}{c}{Frames accepted (\\%)} & \\multicolumn{5}{c}{Detected (\\%) [median delay, min]} \\\\\n"
            "\\cmidrule(lr){2-3}\\cmidrule(lr){4-8}\n"
            "Attack & C0 & C2--C4 & C0 & C1 & C2 & C3 & C4 \\\\\n\\midrule\n")
    for a in [x for x in ATT if x != "none"]:
        r = sec[sec.attack == a].set_index("config")
        def accs(c):
            v = r.loc[c, "acc"]
            return "--" if np.isnan(v) else f"{100 * v:.1f}"
        acc_wm = max(r.loc[c, "acc"] for c in ("C2", "C3", "C4"))
        acc_wm = "--" if np.isnan(acc_wm) else f"{100 * acc_wm:.1f}"
        cells = []
        for c in CONF:
            det, dly = r.loc[c, "det"], r.loc[c, "dly"]
            cells.append(f"{100 * det:.0f}" + ("" if np.isnan(dly) else f" [{dly:.0f}]"))
        f.write(f"{NAME[a]} & {accs('C0')} & {acc_wm} & " + " & ".join(cells) + " \\\\\n")
    f.write("\\bottomrule\n\\end{tabular*}\n\n\\vspace{2pt}\n\\begin{minipage}{\\tblwidth}\\footnotesize\n"
            "Frames accepted: share of injected frames decoded with a valid CRC and, for C2--C4, a valid watermark "
            "(C1 accepts the same frames as C0 at the link). Detected: share of the 60 runs with an alarm after the attack started; "
            "the median delay to the first alarm is given in brackets. --: no injected frames (insider attacks).\n"
            "\\end{minipage}\n\\end{table}\n")

# ---------------------------------------------------------------- attack-free cost by cohort
d["cohort"] = d.name.str.split("#").str[0]
coh = d[d.attack == "none"].groupby(["cohort", "config"])[["tir", "tbr70", "tbr54", "tar180", "n_alarm", "insulin"]].mean()
stats["cohort_none"] = {f"{k[0]}|{k[1]}": v for k, v in coh.round(3).to_dict(orient="index").items()}
fa = d[d.attack == "none"].groupby("config").agg(alarms_per_day=("n_alarm", "mean"), runs_with_alarm=("false_alarm", "mean"),
                                                   honest_q=("n_quar_honest", "mean"))
stats["false_alarms"] = fa.round(4).to_dict(orient="index")

# ---------------------------------------------------------------- collusion
try:
    c = pd.read_csv("../results/collusion.csv")
    cs = c.groupby(["attack", "config", "m"])[["tir", "tbr70", "tbr54", "n_quar_honest", "n_quarantined"]].mean()
    stats["collusion"] = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in cs.round(3).to_dict(orient="index").items()}
except FileNotFoundError:
    pass

json.dump(stats, open("../results/stats.json", "w"), indent=1, default=float)
print(pd.DataFrame({k: v for k, v in stats.items() if "|" in k and k.endswith(("tir", "tbr70"))}).T.round(2).to_string()[:6000])
print(sec.round(3).to_string())
print(fa)
print(coh.round(2))
