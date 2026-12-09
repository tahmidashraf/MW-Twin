"""Link-level Monte Carlo for the molecular watermark (Fig. 2 and Table of link results)."""
import json
import numpy as np
from scipy.stats import chi2
import mc_phy as phy

rng = np.random.default_rng(2026)
TAU = chi2.ppf(0.995, phy.K_WM - 1)
N = 3000
out = {}

# (a) channel impulse responses
tt = np.linspace(1e-3, 0.8, 600)
cir_curves = {}
for d in (8e-6, 10.5e-6, 13e-6):
    c = phy.N_TX * phy.V_RX / (4 * np.pi * phy.D * tt) ** 1.5 * np.exp(-d ** 2 / (4 * phy.D * tt))
    cir_curves[f"{d*1e6:.1f}"] = dict(t=tt.tolist(), c=c.tolist(), samples=phy.cir(d).tolist(),
                                      t_peak=d ** 2 / (6 * phy.D))
out["cir"] = cir_curves

# (b) one received frame: honest vs collision
h = phy.cir(10.5e-6)
s = phy.watermarked_frame(150.0, "demo", 7)
lam_h = phy.LAMBDA0 + phy.mean_counts(s, h)
fake = np.concatenate([rng.integers(0, 2, phy.K_WM), phy.conventional_frame(300.0)[4:]])
out["frame"] = dict(s=s.tolist(), lam=lam_h.tolist(),
                    r_honest=phy.channel(rng, s, h).tolist(),
                    r_attack=phy.channel(rng, s, h, fake, h, 1.0).tolist())


def honest_trial(d, ntx, k, kind):
    hh = phy.cir(d, ntx)
    g = rng.uniform(40, 400)
    if kind == "conv":
        r = phy.channel(rng, phy.conventional_frame(g), hh)
        v, _ = phy.receive_conventional(r, hh)
        return v is not None and abs(v - round(g)) < 1
    old = phy.K_WM
    phy.K_WM = k
    slot = int(rng.integers(1e9))
    r = phy.channel(rng, phy.watermarked_frame(g, "kk", slot), hh)
    v, verdict, _, _ = phy.receive_watermarked(r, hh, "kk", slot, 1.0, chi2.ppf(0.995, k - 1))
    phy.K_WM = old
    return verdict == "ok" and abs(v - round(g)) < 1


# (c) frame success vs distance
dist = np.arange(7, 17.5, 1.0) * 1e-6
fs = {}
for ntx in (2e4, 4e4, 8e4):
    fs[f"conv_{int(ntx)}"] = [float(np.mean([honest_trial(d, ntx, 16, "conv") for _ in range(N // 3)])) for d in dist]
    fs[f"wm_{int(ntx)}"] = [float(np.mean([honest_trial(d, ntx, 16, "wm") for _ in range(N // 3)])) for d in dist]
out["frame_success"] = dict(dist_um=(dist * 1e6).tolist(), **fs)


def attack_trial(alpha, kind, d=10.5e-6, k=16):
    """kind: honest, forge_silent, replay_silent, forge_collide, replay_collide."""
    old = phy.K_WM
    phy.K_WM = k
    hh = phy.cir(d)
    slot = int(rng.integers(1e9))
    g = rng.uniform(60, 300)
    honest = phy.watermarked_frame(g, "kk", slot)
    if kind.startswith("forge"):
        inj = np.concatenate([rng.integers(0, 2, k), phy.conventional_frame(g + 80)[4:]])
    else:
        inj = phy.watermarked_frame(g + 80, "kk", slot - int(rng.integers(1, 500)))
    if kind == "honest":
        r = phy.channel(rng, honest, hh)
    elif kind.endswith("silent"):
        r = phy.channel(rng, None, hh, inj, hh, alpha)
    else:
        r = phy.channel(rng, honest, hh, inj, hh, alpha)
    v, verdict, gof, gn = phy.receive_watermarked(r, hh, "kk", slot, 1.0, chi2.ppf(0.995, k - 1))
    phy.K_WM = old
    altered = verdict == "ok" and abs(v - round(g)) >= 1
    return verdict, gof, altered


# (d) GOF distributions
gofd = {}
for kind, a in (("honest", 0), ("forge_silent", 1.0), ("replay_silent", 1.0),
                ("forge_collide", 0.25), ("replay_collide", 0.25)):
    gofd[kind] = [attack_trial(a, kind)[1] for _ in range(N)]
out["gof"] = gofd
out["tau"] = float(TAU)

# (e) rejection and silent corruption vs alpha (victim transmitting)
alphas = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 1.0, 2.0, 4.0]
rej = {}
for kind in ("forge_collide", "replay_collide"):
    rj, al = [], []
    for a in alphas:
        res = [attack_trial(a, kind) for _ in range(N // 2)]
        rj.append(float(np.mean([r[0] in ("gof", "gain") for r in res])))
        al.append(float(np.mean([r[2] for r in res])))
    rej[kind] = dict(reject=rj, altered=al)
res = [attack_trial(0, "honest") for _ in range(N)]
rej["honest_reject"] = float(np.mean([r[0] in ("gof", "gain") for r in res]))
rej["honest_crc"] = float(np.mean([r[0] == "crc" for r in res]))
for kind in ("forge_silent", "replay_silent"):
    rr = [attack_trial(1.0, kind) for _ in range(N)]
    rej[kind + "_accept"] = float(np.mean([r[0] == "ok" for r in rr]))
out["alpha"] = dict(alphas=alphas, **rej)

# (f) effect of watermark length
ks = [4, 8, 12, 16, 24, 32]
kres = dict(K=ks, reject_weak=[], honest_reject=[], silent_accept=[])
for k in ks:
    kres["reject_weak"].append(float(np.mean([attack_trial(0.1, "forge_collide", k=k)[0] in ("gof", "gain") for _ in range(N // 2)])))
    kres["honest_reject"].append(float(np.mean([attack_trial(0, "honest", k=k)[0] in ("gof", "gain") for _ in range(N // 2)])))
    kres["silent_accept"].append(float(np.mean([attack_trial(1.0, "forge_silent", k=k)[0] == "ok" for _ in range(N // 2)])))
out["K"] = kres

json.dump(out, open("../results/phy_results.json", "w"))
print(json.dumps({k: out[k] for k in ("alpha", "K")}, indent=1))
print({k: [round(x, 3) for x in v] for k, v in out["frame_success"].items()})
