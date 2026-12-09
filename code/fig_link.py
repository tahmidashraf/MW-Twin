"""Fig. 2: link-level behaviour of the molecular watermark (six panels, 3 + 3).
One short legend on top: colour = frame type, line style = frame format; curves that are
specific to one panel are labelled directly inside that panel."""
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import figstyle as fs

fs.setup()
d = json.load(open("../results/phy_results.json"))
fig, axs = plt.subplots(2, 3, figsize=(fs.TEXTWIDTH_IN, 3.8))
axs = axs.ravel()
PURPLE = "#6A3D9A"
BLUE = "#2C7FB8"          # channel model, expected values and frame formats
LAB = dict(fontsize=7.5, color=BLUE)

# (a) impulse responses, labelled directly
ax = axs[0]
for (k, v), ls, ylab in zip(d["cir"].items(), ["-", "--", ":"], [450, 150, 50]):
    t = np.array(v["t"]) * 1e3
    ax.plot(t, v["c"], color=BLUE, ls=ls, lw=1.1)
    ts = (v["t_peak"] + 0.12 * np.arange(len(v["samples"]))) * 1e3
    ax.plot(ts, v["samples"], "o", ms=2.3, color=BLUE)
    i = int(np.argmax(v["c"]))
    ax.annotate(f"$d$ = {float(k):g} µm", xy=(t[i], v["c"][i]), xytext=(230, ylab), va="center",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=BLUE), **LAB)
ax.set_xlim(0, 750)
ax.set_xlabel("Time after release (ms)")
ax.set_ylabel("Expected molecules")
ax.set_yscale("log")
ax.set_ylim(1, 1e3)
fs.panel_label(ax, 0, "Channel response")

# (b) one frame
ax = axs[1]
f = d["frame"]
n = len(f["s"])
x = np.arange(n)
ax.axvspan(-0.5, 15.5, color="#EEF3FA", zorder=0)
ax.bar(x - 0.2, f["r_honest"], width=0.4, color=fs.TEAL)
ax.bar(x + 0.2, f["r_attack"], width=0.4, color=fs.NAVY, alpha=0.85)
ax.step(x, f["lam"], where="mid", color=BLUE, lw=1.0)
ax.text(7.5, 222, "watermark chips", ha="center", **LAB)
ax.text(23, 165, "expected\ncount", ha="center", **LAB)
ax.set_ylim(0, 240)
ax.set_xlabel("Symbol index $j$")
ax.set_ylabel("Counted molecules $r_j$")
ax.set_xlim(-0.8, n - 0.2)
fs.panel_label(ax, 1, "Received frame ($\\alpha$ = 1)")

# (c) frame success vs distance, release size labelled directly
ax = axs[2]
fsr = d["frame_success"]
dist = fsr["dist_um"]
for ntx, mk in ((20000, "o"), (40000, "s"), (80000, "^")):
    ax.plot(dist, fsr[f"wm_{ntx}"], "-", marker=mk, ms=2.5, color=BLUE)
    ax.plot(dist, fsr[f"conv_{ntx}"], "--", color=BLUE, lw=0.9)
    ax.text(dist[-1] + 0.3, fsr[f"wm_{ntx}"][-1], f"{ntx // 1000}k", va="center", **LAB)
ax.set_xlim(dist[0] - 0.3, dist[-1] + 1.8)
ax.set_xlabel("Sensor–receiver distance (µm)")
ax.set_ylabel("Correct frames")
ax.set_ylim(0, 1.03)
fs.panel_label(ax, 2, "Frame delivery ($N_{tx}$)")

# (d) GOF distributions
ax = axs[3]
bins = np.logspace(0, 4.6, 60)
for k, c in (("honest", fs.TEAL), ("forge_silent", fs.RED), ("replay_silent", fs.ORANGE),
             ("forge_collide", fs.NAVY)):
    ax.hist(d["gof"][k], bins=bins, histtype="step", color=c, lw=1.1, density=True)
ax.axvline(d["tau"], color=BLUE, ls=":", lw=1.1)
ax.text(d["tau"] * 1.12, 2.5e-7, "$\\tau_\\Gamma$", fontsize=9, ha="left", color=BLUE)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Goodness-of-fit statistic $\\Gamma_i$")
ax.set_ylabel("Density")
ax.set_ylim(1e-7, 3e0)
ax.set_yticks([1e-6, 1e-4, 1e-2, 1])
fs.panel_label(ax, 3, "Watermark statistic")

# (e) rejection vs alpha
ax = axs[4]
a = d["alpha"]
ax.semilogx(a["alphas"], a["forge_collide"]["reject"], "-o", ms=2.5, color=fs.RED)
ax.semilogx(a["alphas"], a["replay_collide"]["reject"], "-s", ms=2.5, color=fs.ORANGE)
ax.semilogx(a["alphas"], a["forge_collide"]["altered"], "-^", ms=2.5, color=PURPLE)
ax.axhline(a["honest_reject"], color=fs.TEAL, lw=1.1)
ax.set_xlabel("Injected release $\\alpha$ (fraction of $N_{tx}$)")
ax.set_ylabel("Fraction rejected or accepted")
ax.set_ylim(-0.03, 1.03)
fs.panel_label(ax, 4, "Collision attacks")

# (f) watermark length
ax = axs[5]
k = d["K"]
ax.plot(k["K"], k["reject_weak"], "-o", ms=2.5, color=fs.RED)
ax.plot(k["K"], k["honest_reject"], "-s", ms=2.5, color=fs.TEAL)
ax.plot(k["K"], k["silent_accept"], "-^", ms=2.5, color=PURPLE)
over = [kk / (kk + 13) for kk in k["K"]]
ax.plot(k["K"], over, ":", color=BLUE, lw=1.3)
ax.text(k["K"][-1], 0.5, "chip overhead", ha="right", va="top", **LAB)
ax.set_xlabel("Watermark length $K$ (chips)")
ax.set_ylabel("Fraction rejected or accepted")
ax.set_ylim(-0.03, 1.03)
fs.panel_label(ax, 5, "Watermark length ($\\alpha$ = 0.1)")

fig.tight_layout(w_pad=1.0, h_pad=1.0)
H = [Line2D([], [], color=fs.TEAL, lw=1.6, label="honest frame"),
     Line2D([], [], color=fs.RED, lw=1.6, label="forged frame"),
     Line2D([], [], color=fs.ORANGE, lw=1.6, label="replayed frame"),
     Line2D([], [], color=fs.NAVY, lw=1.6, label="collision"),
     Line2D([], [], color=PURPLE, lw=1.6, label="forged value accepted"),
     Line2D([], [], color=BLUE, lw=1.2, label="watermarked frame"),
     Line2D([], [], color=BLUE, lw=1.0, ls="--", label="conventional frame")]
fs.top_legend(fig, H, ncol=4, fontsize=7.5)
fs.save(fig, "../out/figs/fig2_link")
print("ok")
