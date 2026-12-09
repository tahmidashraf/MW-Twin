"""Diffusive molecular link between an implanted nano-sensor and the bio-cyber gateway.

Point transmitter, passive spherical receiver, free 3-D diffusion, on-off keying.
Received counts are Poisson with mean lambda0 + a * sum_k N_tx h_k s_{j-k}.
"""
import hashlib
import numpy as np

# ---- channel constants (SI units) ----
D = 8e-10            # diffusion coefficient of the signalling molecule, m^2/s
R_RX = 2.0e-6        # receiver radius, m
T_S = 0.12           # symbol interval, s
L_ISI = 6            # channel memory in symbols
LAMBDA0 = 3.0        # background molecules per sample
N_TX = 4.0e4        # molecules released for a '1'
V_RX = 4.0 / 3.0 * np.pi * R_RX ** 3

N_DATA = 9           # glucose code, 1 mg/dL steps from 20 to 531 mg/dL
N_CRC = 4
K_WM = 16            # watermark chips (proposed frame)
PILOT = np.array([1, 0, 1, 0])  # pilot of the conventional frame


def cir(d, n_tx=N_TX):
    """Expected molecules counted at each symbol sample for one release at distance d."""
    t_peak = d ** 2 / (6 * D)
    t = t_peak + T_S * np.arange(L_ISI)
    c = 1.0 / (4 * np.pi * D * t) ** 1.5 * np.exp(-d ** 2 / (4 * D * t))
    return n_tx * V_RX * c


def mean_counts(s, h, gain=1.0):
    """Noise-free received mean for symbol sequence s (ISI included, no background)."""
    return gain * np.convolve(s, h)[: len(s)]


def crc4(bits):
    """CRC-4 (x^4 + x + 1) over a bit array."""
    reg = [0, 0, 0, 0]
    for b in bits:
        fb = int(b) ^ reg[0]
        reg = [reg[1], reg[2], reg[3] ^ fb, fb]
    return np.array(reg, dtype=int)


def encode_value(g):
    code = int(np.clip(round(g) - 20, 0, 2 ** N_DATA - 1))
    return np.array([(code >> (N_DATA - 1 - i)) & 1 for i in range(N_DATA)], dtype=int)


def decode_value(bits):
    code = 0
    for b in bits:
        code = (code << 1) | int(b)
    return code + 20.0


def keystream(key, slot, n):
    """G(k_i, t): per-slot keystream. A lightweight stream cipher plays this role on the
    nano-sensor; SHA-256 seeding of PCG64 stands in for it in simulation."""
    seed = int.from_bytes(hashlib.sha256(f"{key}|{slot}".encode()).digest()[:8], "little")
    return np.random.default_rng(seed).integers(0, 2, n)


# ---------------------------------------------------------------- frames
def conventional_frame(g):
    data = encode_value(g)
    return np.concatenate([PILOT, data, crc4(data)])


def watermarked_frame(g, key, slot):
    ks = keystream(key, slot, K_WM + N_DATA + N_CRC)
    data = encode_value(g)
    payload = np.concatenate([data, crc4(data)]) ^ ks[K_WM:]
    return np.concatenate([ks[:K_WM], payload])


# ---------------------------------------------------------------- receiver
def _dfe_detect(r, h, gain, start, known_prefix):
    """Decision-feedback Poisson ML detection of r[start:] given known symbols before."""
    s_hat = list(known_prefix)
    for j in range(start, len(r)):
        isi = LAMBDA0 + gain * sum(h[k] * s_hat[j - k] for k in range(1, min(L_ISI, j + 1)))
        l1 = isi + gain * h[0]
        l0 = isi
        # Poisson log-likelihood ratio
        llr = r[j] * np.log(l1 / l0) - (l1 - l0)
        s_hat.append(1 if llr > 0 else 0)
    return np.array(s_hat[start:], dtype=int)


def receive_conventional(r, h):
    """Pilot-trained receiver: estimates the gain from the pilot, then DFE-detects data."""
    p = mean_counts(PILOT, h)
    gain = max((r[: len(PILOT)] - LAMBDA0) @ p / (p @ p), 1e-3)
    bits = _dfe_detect(r, h, gain, len(PILOT), PILOT)
    data, crc = bits[:N_DATA], bits[N_DATA:]
    ok = np.array_equal(crc4(data), crc)
    return (decode_value(data) if ok else None), gain


def receive_watermarked(r, h, key, slot, gain_ref, tau_gof, gain_band=(0.6, 1.6)):
    """Watermark verification then payload recovery.

    Returns (value or None, verdict, gof, gain)."""
    ks = keystream(key, slot, K_WM + N_DATA + N_CRC)
    w = ks[:K_WM]
    m = mean_counts(w, h)
    rw = r[:K_WM]
    gain = max((rw - LAMBDA0) @ m / (m @ m), 1e-3)
    lam = LAMBDA0 + gain * m
    gof = float(np.sum((rw - lam) ** 2 / lam))
    ratio = gain / gain_ref
    if gof > tau_gof:
        return None, "gof", gof, gain
    if not (gain_band[0] <= ratio <= gain_band[1]):
        return None, "gain", gof, gain
    bits = _dfe_detect(r, h, gain, K_WM, w) ^ ks[K_WM:]
    data, crc = bits[:N_DATA], bits[N_DATA:]
    if not np.array_equal(crc4(data), crc):
        return None, "crc", gof, gain
    return decode_value(data), "ok", gof, gain


def channel(rng, s_honest, h, s_inj=None, h_inj=None, alpha=0.0):
    """Received counts for an honest frame (may be None) plus an optional injected frame
    whose release is alpha times N_TX."""
    n = len(s_honest) if s_honest is not None else len(s_inj)
    lam = np.full(n, LAMBDA0)
    if s_honest is not None:
        lam += mean_counts(s_honest, h)
    if s_inj is not None and alpha > 0:
        lam += alpha * mean_counts(s_inj[:n], h_inj)
    return rng.poisson(lam).astype(float)
