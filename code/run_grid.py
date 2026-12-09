"""Parallel driver.  usage: python run_grid.py <experiment> <out.csv>"""
import sys
import itertools
import multiprocessing as mp
import pandas as pd

PATIENTS = list(range(1, 31))


def jobs(exp):
    if exp == "tune":            # training seeds only, never reported as results
        for p, s, a, c in itertools.product(PATIENTS, [100, 101], ["none", "insider_bias", "insider_drift"], ["C3", "C4"]):
            yield dict(pid=p, seed=s, attack=a, config=c)
    elif exp == "tune2":         # training seeds, check of the twin-uncertainty fix
        for p, s, (a, m), c in itertools.product(PATIENTS, [100, 101],
                                                 [("none", 2), ("fab", 2), ("insider_bias", 3), ("insider_drift", 2)],
                                                 ["C3", "C4"]):
            yield dict(pid=p, seed=s, attack=a, config=c, m_insider=m)
    elif exp == "main_c4":       # rerun of the C4 column after the twin-uncertainty fix
        for p, s, a in itertools.product(PATIENTS, [0, 1],
                                         ["none", "fab", "replay", "sybil", "insider_bias", "insider_drift"]):
            yield dict(pid=p, seed=s, attack=a, config="C4")
    elif exp == "collusion_c4":
        for p, s, a, m in itertools.product(PATIENTS, [0, 1], ["insider_bias", "insider_drift"], [1, 2, 3, 4, 5]):
            yield dict(pid=p, seed=s, attack=a, config="C4", m_insider=m)
    elif exp == "sweep":         # sensitivity to attack strength (seed 0, all 30 subjects)
        for p in PATIENTS:
            for al in [0.05, 0.1, 0.2, 0.5, 1.0, 3.0]:
                for c in ["C0", "C4"]:
                    yield dict(pid=p, seed=0, attack="fab", config=c, alpha=al)
            for b in [20.0, 45.0, 90.0, 150.0]:
                for c in ["C3", "C4"]:
                    yield dict(pid=p, seed=0, attack="insider_bias", config=c, m_insider=3, bias=b)
            for T in [75.0, 150.0, 300.0, 600.0]:
                for m in [2, 3]:
                    for c in ["C3", "C4"]:
                        yield dict(pid=p, seed=0, attack="insider_drift", config=c, m_insider=m, drift_T=T)
    elif exp == "ablation":      # C4 with one part switched off at a time (seed 0)
        for p in PATIENTS:
            for abl in [(), ("gate",), ("hold",), ("arb",), ("freeze",)]:
                for a, m in [("none", 2), ("fab", 2), ("insider_bias", 3), ("insider_drift", 2)]:
                    yield dict(pid=p, seed=0, attack=a, config="C4", m_insider=m, ablate=abl)
    elif exp == "main":
        for p, s, a, c in itertools.product(PATIENTS, [0, 1],
                                            ["none", "fab", "replay", "sybil", "insider_bias", "insider_drift"],
                                            ["C0", "C1", "C2", "C3", "C4"]):
            yield dict(pid=p, seed=s, attack=a, config=c)
    elif exp == "collusion":
        for p, s, a, c, m in itertools.product(PATIENTS, [0, 1], ["insider_bias", "insider_drift"],
                                               ["C1", "C3", "C4"], [1, 2, 3, 4, 5]):
            yield dict(pid=p, seed=s, attack=a, config=c, m_insider=m)


def work(kw):
    import closed_loop as cl
    try:
        o = cl.run(**kw)
        o.pop("qlog", None)
        o["exp_bias"], o["exp_T"] = kw.get("bias", 90.0), kw.get("drift_T", 300.0)
        return o
    except Exception as e:  # keep the grid going, record the failure
        return dict(kw, error=repr(e))


if __name__ == "__main__":
    exp, out = sys.argv[1], sys.argv[2]
    js = list(jobs(exp))
    with mp.Pool(7) as pool:
        rows = []
        for k, r in enumerate(pool.imap_unordered(work, js, chunksize=2)):
            rows.append(r)
            if k % 100 == 0:
                print(k, len(js), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("done", len(rows))
