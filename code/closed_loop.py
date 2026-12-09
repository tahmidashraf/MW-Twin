"""Closed-loop insulin delivery over an IoBNT sensing link, with and without the
proposed defences.  One call of run() simulates one virtual patient for two days:
day 1 is the attack-free enrolment day used for calibration, day 2 is evaluated."""
import warnings
import numpy as np
import pandas as pd
from scipy.stats import chi2

warnings.filterwarnings("ignore")
import logging
logging.disable(logging.CRITICAL)

from simglucose.patient.t1dpatient import T1DPatient, Action
from simglucose.analysis.risk import risk_index
import pkg_resources

import mc_phy as phy
from twin import Twin, SLOT

QUEST = pd.read_csv(pkg_resources.resource_filename("simglucose", "params/Quest.csv"))
PARAMS = pd.read_csv(pkg_resources.resource_filename("simglucose", "params/vpatient_params.csv"))

N_SENS = 5            # enrolled nano-sensors
N_SLOTS = 12          # TDMA slots per frame round (7 spare for hot-swap enrolment)
DAY = 1440
ATTACK_START = DAY + 360
T_END = 2 * DAY
TAU_GOF = chi2.ppf(0.995, phy.K_WM - 1)
Q_K, Q_H = 2.5, 15.0          # quarantine CUSUM drift and threshold
TW_K, TW_H = 2.0, 12.0       # twin-innovation CUSUM drift and threshold
CTRL_TARGET, CTRL_MAX, CTRL_SUSPEND = 130.0, 3.0, 90.0
MEAL_SCALE_MIN = 0.4
ARB = 2.0                     # twin-arbitration threshold, in units of sigma_nu

CONFIGS = ["C0", "C1", "C2", "C3", "C4"]
CONFIG_NAMES = {"C0": "No defence", "C1": "Plausibility checks", "C2": "Watermark",
                "C3": "Watermark + robust fusion", "C4": "Full (proposed)"}
ATTACKS = ["none", "fab", "replay", "sybil", "insider_bias", "insider_drift"]


def scenario(rng):
    """Meals (minute, grams, announced) for two days, randomised per seed."""
    meals = []
    for day in range(2):
        b = day * DAY
        meals.append((b + int(rng.integers(390, 450)), float(rng.uniform(40, 60)), True))
        meals.append((b + int(rng.integers(720, 780)), float(rng.uniform(60, 85)), True))
        meals.append((b + int(rng.integers(1080, 1140)), float(rng.uniform(60, 90)), True))
        # unannounced snack (the twin does not see it)
        meals.append((b + int(rng.integers(900, 990)), float(rng.uniform(15, 30)), False))
    return meals


class Sensor:
    def __init__(self, rng):
        self.gain = 1 + rng.normal(0, 0.03)
        self.offset = rng.normal(0, 4)
        self.e = 0.0
        self.d = rng.uniform(8e-6, 13e-6)
        self.h = phy.cir(self.d)

    def read(self, g, rng):
        self.e = 0.7 * self.e + rng.normal(0, 5 * np.sqrt(1 - 0.49))
        return self.gain * g + self.offset + self.e


def run(pid, seed, attack="none", config="C4", m_insider=2, alpha=3.0, keep_trace=False,
        bias=90.0, drift_T=300.0, ablate=()):
    """bias: insider step (mg/dL); drift_T: minutes for the insider drift to reach +150 mg/dL;
    ablate: parts of C4 switched off, any of {"gate", "hold", "arb", "freeze"}."""
    ablate = tuple(ablate)
    rng = np.random.default_rng(seed * 1000 + pid)
    name = PARAMS.Name.iloc[pid - 1]
    q = QUEST[QUEST.Name == name].iloc[0]
    CR, CF = float(q.CR), float(q.CF)
    BW, u2ss = float(PARAMS.BW.iloc[pid - 1]), float(PARAMS.u2ss.iloc[pid - 1])
    b0 = u2ss * BW / 6000.0
    patient = T1DPatient.withID(pid)
    meals = scenario(rng)
    # meal size scaled to body weight (70 kg reference), as children eat smaller meals
    wscale = float(np.clip(BW / 70.0, MEAL_SCALE_MIN, 1.0))
    meals = [(m[0], m[1] * wscale, m[2]) for m in meals]
    meal_at = {m[0]: m for m in meals}
    sensors = [Sensor(rng) for _ in range(N_SENS)]
    keys = [f"k{pid}-{seed}-{i}" for i in range(N_SENS)]
    gain_ref = np.ones(N_SENS)
    compromised = list(range(m_insider)) if attack.startswith("insider") else []

    twin = Twin(isf=CF, csf=CF / CR, basal=b0, g0=float(patient.observation.Gsub),
                horizon_min=T_END)
    recorded = {i: [] for i in range(N_SENS)}      # attacker's recordings for replay
    S_q = np.zeros(N_SENS)
    quarantined = np.zeros(N_SENS, bool)
    sigma_r = 8.0
    offs = np.zeros(N_SENS)
    day1_res = {k: [] for k in range(N_SENS)}
    resid_hist = {k: [] for k in range(N_SENS)}
    day1_nu = []
    sigma_nu = 8.0
    cus_p = cus_n = 0.0
    hold = False
    hold_since = None
    hold_step = False
    agree_run = 0
    cautious_until = -1
    last_fused = None
    last_seen = 0
    est_hist = []
    alarms = []                 # (minute, kind)
    qlog = []
    stats = dict(inj_frames=0, inj_accepted=0, honest_frames=0, honest_rejected=0,
                 crc_drop=0)
    bg_trace, est_trace, ins_trace, true_trace = [], [], [], []
    tr = dict(vals=[], fused=[], pred=[], cp=[], cn=[], hold=[], nq=[], rate=[])
    rate = b0
    t = 0
    while t < T_END:
        g_true = float(patient.observation.Gsub)
        attacking = attack != "none" and t >= ATTACK_START
        slot = t // SLOT
        values = {}            # identity -> decoded value accepted by the receiver
        phy_rej = 0
        # worst-case attacker: knows the true glucose and ramps the forged value up slowly
        # enough (0.5 mg/dL/min) to pass rate-of-change limits
        tgt = g_true + min(150.0, 0.5 * (t - ATTACK_START)) if attacking else g_true
        # ------------------------------------------------ enrolled sensors
        for i, s in enumerate(sensors):
            v_true = s.read(g_true, rng)
            if attacking and i in compromised:
                if attack == "insider_bias":
                    v_true = v_true + bias
                else:
                    ramp = min(1.0, (t - ATTACK_START) / drift_T)
                    v_true = v_true + 150.0 * ramp
            inj = None
            if attacking and attack in ("fab", "replay"):
                inj = True
            if config in ("C0", "C1"):
                frame = phy.conventional_frame(v_true)
                if t < DAY and 1080 + 30 <= t % DAY < 1080 + 150:
                    recorded[i].append(frame)
                if inj:
                    if attack == "fab":
                        fake = phy.conventional_frame(tgt)
                    else:
                        fake = recorded[i][slot % len(recorded[i])]
                    r = phy.channel(rng, frame, s.h, fake, s.h, alpha)
                    stats["inj_frames"] += 1
                else:
                    r = phy.channel(rng, frame, s.h)
                    stats["honest_frames"] += 1
                v, _ = phy.receive_conventional(r, s.h)
                if v is None:
                    stats["crc_drop"] += 1
                elif inj:
                    stats["inj_accepted"] += 1
            else:
                frame = phy.watermarked_frame(v_true, keys[i], slot)
                if t < DAY and 1080 + 30 <= t % DAY < 1080 + 150:
                    recorded[i].append(frame)
                if inj:
                    if attack == "fab":
                        fake = np.concatenate([rng.integers(0, 2, phy.K_WM),
                                               phy.conventional_frame(tgt)[4:]])
                    else:
                        fake = recorded[i][slot % len(recorded[i])]
                    r = phy.channel(rng, frame, s.h, fake, s.h, alpha)
                    stats["inj_frames"] += 1
                else:
                    r = phy.channel(rng, frame, s.h)
                    stats["honest_frames"] += 1
                v, verdict, gof, gn = phy.receive_watermarked(r, s.h, keys[i], slot,
                                                               gain_ref[i], TAU_GOF)
                if verdict in ("gof", "gain"):
                    phy_rej += 1
                    if not inj:
                        stats["honest_rejected"] += 1
                elif verdict == "crc":
                    stats["crc_drop"] += 1
                elif inj:
                    stats["inj_accepted"] += 1
                if verdict == "ok" and t < DAY:
                    gain_ref[i] = 0.95 * gain_ref[i] + 0.05 * gn if t > 60 else gn
            if v is not None:
                values[i] = v - offs[i]
        # ------------------------------------------------ enrolment-day calibration
        if t < DAY and len(values) >= 3:
            med0 = float(np.median(list(values.values())))
            for k, v in values.items():
                day1_res[k].append(v - med0)
        if t == DAY - SLOT:
            offs = np.array([float(np.median(day1_res[k])) if day1_res[k] else 0.0
                             for k in range(N_SENS)])
            pooled = np.concatenate([np.array(day1_res[k]) - offs[k] for k in range(N_SENS)])
            sigma_r = max(3.0, 1.4826 * float(np.median(np.abs(pooled))))
        # ------------------------------------------------ Sybil identities in spare slots
        if attacking and attack == "sybil":
            for j in range(N_SENS, N_SLOTS - 1):
                h = phy.cir(10e-6)
                if config in ("C0", "C1"):
                    r = phy.channel(rng, None, h, phy.conventional_frame(tgt), h, 1.0)
                    v, _ = phy.receive_conventional(r, h)
                    stats["inj_frames"] += 1
                    if v is not None:
                        values[j] = v
                        stats["inj_accepted"] += 1
                else:
                    # unenrolled identity: no keystream exists, frame cannot verify
                    fake = np.concatenate([rng.integers(0, 2, phy.K_WM),
                                           phy.conventional_frame(tgt)[4:]])
                    r = phy.channel(rng, None, h, fake, h, 1.0)
                    stats["inj_frames"] += 1
                    phy_rej += 1
        if phy_rej >= 2:
            alarms.append((t, "phy"))

        # ------------------------------------------------ fusion
        if config == "C1":
            ok = {}
            for k, v in values.items():
                if not (40 <= v <= 400):
                    continue
                if last_fused is not None and abs(v - last_fused) > 25:
                    continue
                ok[k] = v
            if len(values) - len(ok) >= 2 and t >= DAY:
                alarms.append((t, "plausibility"))
            values = ok
        if config in ("C3", "C4"):
            g_pred = None
            if config == "C4":
                if t >= SLOT:
                    twin.predict(t)
                g_pred = float(twin.x[0])
            vals = {k: v for k, v in values.items() if not quarantined[k]}
            if config == "C4":
                for k, v in vals.items():
                    resid_hist[k].append(v - g_pred)
            if len(vals) >= 2:
                med = float(np.median(list(vals.values())))
                flagged = []
                for k, v in vals.items():
                    z = abs(v - med) / sigma_r
                    if t >= DAY:
                        S_q[k] = max(0.0, S_q[k] + z - Q_K)
                        if S_q[k] > Q_H:
                            flagged.append(k)
                if flagged:
                    to_q = flagged
                    if config == "C4":
                        # twin arbitration: the sensors that disagree with the patient model
                        # are removed, whichever side of the median they sit on
                        e = {k: float(np.mean(resid_hist[k][-6:])) for k in vals}
                        rest = [k for k in vals if k not in flagged]
                        if rest:
                            e_f = abs(float(np.median([e[k] for k in flagged])))
                            e_r = abs(float(np.median([e[k] for k in rest])))
                            # the twin's own uncertainty grows while it runs open loop, so a
                            # stale twin cannot overrule the median
                            s_arb = float(np.sqrt(sigma_nu ** 2 + twin.P[0, 0]))
                            if "arb" not in ablate and len(flagged) >= 2 and e_f <= ARB * s_arb and e_r > 2 * ARB * s_arb:
                                to_q = rest
                                for k in flagged:
                                    S_q[k] = 0.0
                    qlog.append((t, sorted(flagged), sorted(to_q), {k: round(e[k],1) for k in vals} if config == 'C4' else None, round(sigma_nu,1), round(med,1)))
                    for k in to_q:
                        quarantined[k] = True
                    alarms.append((t, "quarantine"))
                vals = {k: v for k, v in vals.items() if not quarantined[k]}
            fused = float(np.median(list(vals.values()))) if vals else None
        else:
            fused = float(np.mean(list(values.values()))) if values else None

        # ------------------------------------------------ digital twin (C4)
        g_hat = fused
        if config == "C4":
            live = {k: v for k, v in values.items() if k < N_SENS and not quarantined[k]}
            spread = (max(abs(v - fused) for v in live.values()) / sigma_r
                      if (live and fused is not None) else 0.0)
            dispute = ("freeze" not in ablate) and (spread > 3.0 or any(S_q[k] > Q_H / 3 for k in range(N_SENS) if not quarantined[k]))
            if fused is not None:
                nu = fused - g_pred
                if t < DAY:
                    day1_nu.append(nu)
                    twin.update(fused)
                    if t == DAY - SLOT:
                        sigma_nu = max(4.0, 1.4826 * float(np.median(np.abs(day1_nu))))
                else:
                    z = nu / sigma_nu
                    step = last_fused is not None and abs(fused - last_fused) > 20
                    if not hold:
                        cus_p = max(0.0, cus_p + z - TW_K)
                        cus_n = max(0.0, cus_n - z - TW_K)
                        if cus_p > TW_H or cus_n > TW_H:
                            alarms.append((t, "twin"))
                            if step and "hold" not in ablate:
                                hold, hold_since, hold_step, agree_run = True, t, True, 0
                            else:
                                # smooth disagreement: re-anchor the twin, cap insulin for 3 h
                                twin.resync(fused)
                                cus_p = cus_n = 0.0
                                cautious_until = t + 180
                        elif not dispute:
                            twin.update(fused)
                    else:
                        hold_step = hold_step or step
                        agree_run = agree_run + 1 if abs(z) < 2.0 else 0
                        recent = [e for (_, e) in est_hist[-12:] if e is not None]
                        jumpy = len(recent) >= 2 and max(abs(np.diff(recent))) > 20
                        if agree_run >= 3:
                            hold, cus_p, cus_n = False, 0.0, 0.0
                            twin.update(fused)
                        elif (not hold_step) and t - hold_since >= 90 and not jumpy:
                            twin.resync(fused)
                            hold, cus_p, cus_n = False, 0.0, 0.0
                            cautious_until = t + 180
            if hold:
                g_hat = None
            elif fused is None:
                g_hat = None                  # no verified reading: basal only
            else:
                g_hat = fused
        est_hist.append((t, fused))
        if fused is not None:
            last_fused = fused
            last_seen = t

        # ------------------------------------------------ controller
        iob = twin.iob_net(t - 1) if t > 0 else 0.0
        meal_now = [m for m in meals if t <= m[0] < t + SLOT and m[2]]
        bolus = 0.0
        if g_hat is not None:
            prev = [e for (_, e) in est_hist[-4:-1] if e is not None]
            trend = (g_hat - prev[0]) / (SLOT * len(prev)) if prev else 0.0
            trend = float(np.clip(trend, -3, 3))
            gp = g_hat + 30 * trend
            need = (gp - CTRL_TARGET) / CF - iob
            rate = float(np.clip(b0 + need / 60.0, 0.0, CTRL_MAX * b0))
            if g_hat < 80 or gp < CTRL_SUSPEND:
                rate = 0.0
            for m in meal_now:
                bolus += m[1] / CR + max(0.0, (g_hat - 150.0) / CF)
        else:
            rate = b0
            for m in meal_now:
                bolus += m[1] / CR
        if config == "C4" and "gate" not in ablate:
            # safety gate: predictive suspend and insulin-on-board ceiling
            # an open-loop twin is not trusted after 60 min without a verified reading
            if t - last_seen <= 60 and twin.forecast(t, 30) < 80 and not meal_now:
                rate = 0.0
            cap = (200.0 - 120.0) / CF if t < cautious_until else (300.0 - 120.0) / CF
            meal_ins = sum(m[1] / CR for m in meal_now)
            excess = iob + (rate - b0) * SLOT + bolus - meal_ins
            if excess > cap:
                cut = excess - cap
                r_cut = min(cut, SLOT * max(0.0, rate - b0))
                rate -= r_cut / SLOT
                bolus = max(meal_ins, bolus - (cut - r_cut))
        # ------------------------------------------------ apply for SLOT minutes
        for k in range(SLOT):
            minute = t + k
            cho = sum(m[1] for m in meals if m[0] == minute)
            ann = sum(m[1] for m in meals if m[0] == minute and m[2])
            u = rate + (bolus if k == 0 else 0.0)
            patient.step(Action(CHO=cho, insulin=u))
            twin.record(minute, u, ann)
            bg_trace.append(float(patient.observation.Gsub))
            ins_trace.append(u)
        est_trace.append(np.nan if g_hat is None else g_hat)
        true_trace.append(g_true)
        if keep_trace:
            tr["vals"].append([values.get(k, np.nan) for k in range(N_SENS)])
            tr["fused"].append(np.nan if fused is None else fused)
            tr["pred"].append(float(twin.x[0]))
            tr["cp"].append(cus_p)
            tr["cn"].append(cus_n)
            tr["hold"].append(bool(hold))
            tr["nq"].append(int(quarantined.sum()))
            tr["rate"].append(rate)
        t += SLOT

    bg = np.array(bg_trace[DAY:])
    lbgi, hbgi, ri = risk_index(list(np.clip(bg, 1, 600)), len(bg))
    day2_alarms = [a for a in alarms if a[0] >= DAY]
    first_attack_alarm = next((a[0] for a in alarms if a[0] >= ATTACK_START), None)
    first_any = next((a[0] for a in day2_alarms), None)
    out = dict(qlog=qlog, pid=pid, name=name, seed=seed, attack=attack, config=config,
               m=m_insider if attack.startswith("insider") else 0,
               tir=float(np.mean((bg >= 70) & (bg <= 180)) * 100),
               tbr70=float(np.mean(bg < 70) * 100), tbr54=float(np.mean(bg < 54) * 100),
               tar180=float(np.mean(bg > 180) * 100), tar250=float(np.mean(bg > 250) * 100),
               mean_bg=float(bg.mean()), min_bg=float(bg.min()), max_bg=float(bg.max()),
               lbgi=float(lbgi), hbgi=float(hbgi), ri=float(ri),
               insulin=float(np.sum(ins_trace[DAY:])),
               n_alarm=len(day2_alarms),
               alarm_types=";".join(sorted({a[1] for a in day2_alarms})),
               detect_delay=(first_attack_alarm - ATTACK_START) if (attack != "none" and first_attack_alarm is not None) else np.nan,
               false_alarm=(attack == "none" and first_any is not None),
               n_quarantined=int(quarantined.sum()),
               n_quar_honest=int(sum(quarantined[k] for k in range(N_SENS) if k not in compromised)),
               bias=bias, drift_T=drift_T, alpha=alpha, ablate="+".join(ablate) or "full",
               **stats)
    if keep_trace:
        out["trace"] = {k: np.array(v) for k, v in tr.items()}
        out["trace_true"] = np.array(true_trace)
        out["alarms"] = list(alarms)
        out["trace_bg"] = np.array(bg_trace)
        out["trace_est"] = np.array(est_trace)
        out["trace_ins"] = np.array(ins_trace)
    return out
