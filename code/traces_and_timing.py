"""Glucose traces for Fig. 3 and per-slot gateway timing for the cost table."""
import time
import pickle
import numpy as np
from scipy.stats import chi2
import multiprocessing as mp


def trace_job(kw):
    import closed_loop as cl
    o = cl.run(keep_trace=True, **kw)
    return kw, o


def timing():
    import mc_phy as phy
    from twin import Twin
    rng = np.random.default_rng(5)
    h = phy.cir(10.5e-6)
    tau = chi2.ppf(0.995, phy.K_WM - 1)
    frames = []
    for t in range(2000):
        s = phy.watermarked_frame(rng.uniform(60, 300), "k", t)
        frames.append((t, phy.channel(rng, s, h)))
    t0 = time.perf_counter()
    for t, r in frames:
        phy.receive_watermarked(r, h, "k", t, 1.0, tau)
    wm = (time.perf_counter() - t0) / len(frames)
    conv = []
    for t in range(2000):
        conv.append(phy.channel(rng, phy.conventional_frame(rng.uniform(60, 300)), h))
    t0 = time.perf_counter()
    for r in conv:
        phy.receive_conventional(r, h)
    cv = (time.perf_counter() - t0) / len(conv)
    tw = Twin(isf=40, csf=4, basal=0.02, g0=140, horizon_min=3000)
    for m in range(2000):
        tw.record(m, 0.02 + 0.01 * np.sin(m / 50), 1.0 if m % 300 == 0 else 0.0)
    t0 = time.perf_counter()
    n = 0
    for t in range(1500, 2000, 5):
        tw.predict(t)
        tw.innovation(140.0)
        tw.update(140.0)
        tw.forecast(t, 30)
        n += 1
    twin_t = (time.perf_counter() - t0) / n
    t0 = time.perf_counter()
    for _ in range(20000):
        v = rng.normal(140, 5, 5)
        np.median(v)
    fuse = (time.perf_counter() - t0) / 20000
    ks_t0 = time.perf_counter()
    for t in range(20000):
        phy.keystream("k", t, 29)
    ks = (time.perf_counter() - ks_t0) / 20000
    return dict(wm_frame_ms=wm * 1e3, conv_frame_ms=cv * 1e3, twin_slot_ms=twin_t * 1e3,
                fusion_slot_ms=fuse * 1e3, keystream_ms=ks * 1e3)


if __name__ == "__main__":
    jobs = []
    for a in ("fab", "sybil", "insider_drift", "none"):
        for c in ("C0", "C1", "C3", "C4"):
            jobs.append(dict(pid=11, seed=0, attack=a, config=c))
    for c in ("C0", "C1", "C3", "C4"):
        jobs.append(dict(pid=11, seed=0, attack="insider_bias", config=c, m_insider=3))
    with mp.Pool(4) as pool:
        res = pool.map(trace_job, jobs)
    out = {}
    for kw, o in res:
        key = (kw["attack"], kw["config"], kw.get("m_insider", 2))
        out[key] = dict(bg=o["trace_bg"], est=o["trace_est"], ins=o["trace_ins"],
                        tir=o["tir"], tbr70=o["tbr70"], min_bg=o["min_bg"])
    tm = timing()
    pickle.dump(dict(traces=out, timing=tm), open("../results/traces_timing.pkl", "wb"))
    print(tm)
