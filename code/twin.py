"""Patient digital twin used by the gateway: insulin-action and carbohydrate-absorption
kernels plus a two-state Kalman filter (glucose, slow bias)."""
import numpy as np

TD, TP = 360.0, 75.0      # insulin duration of action and peak, min
T_CARB = 45.0             # carbohydrate absorption time constant, min
SLOT = 5                  # minutes per gateway slot


def insulin_kernels():
    tau = TP * (1 - TP / TD) / (1 - 2 * TP / TD)
    a = 2 * tau / TD
    S = 1 / (1 - a + (1 + a) * np.exp(-TD / tau))
    t = np.arange(0, int(TD) + 1, dtype=float)
    act = S / tau ** 2 * t * (1 - t / TD) * np.exp(-t / tau)
    iob = 1 - S * (1 - a) * ((t ** 2 / (tau * TD * (1 - a)) - t / tau - 1) * np.exp(-t / tau) + 1)
    act = act / act.sum()
    return act, np.clip(iob, 0, 1)


def carb_kernel():
    t = np.arange(0, 360, dtype=float)
    f = t / T_CARB ** 2 * np.exp(-t / T_CARB)
    return f / f.sum()


ACT, IOB = insulin_kernels()
CARB = carb_kernel()


class Twin:
    """Per-minute effect model driven by delivered insulin (deviation from basal) and
    announced carbohydrates; glucose state corrected by fused readings in a Kalman filter."""

    def __init__(self, isf, csf, basal, g0, horizon_min, q_g=4.0, q_b=0.0025, r=36.0):
        self.isf, self.csf, self.basal = isf, csf, basal
        n = horizon_min + 400
        self.ins_dev = np.zeros(n)        # U/min above (or below) basal
        self.carbs = np.zeros(n)          # g eaten per minute (announced only)
        self.x = np.array([g0, 0.0])
        self.P = np.diag([100.0, 0.01])
        self.Q = np.diag([q_g, q_b])
        self.R = r

    def record(self, minute, insulin_rate, cho):
        self.ins_dev[minute] = insulin_rate - self.basal
        self.carbs[minute] = cho

    def effect(self, t0, t1):
        """Glucose change over minutes [t0, t1) explained by insulin and carbs."""
        total = 0.0
        for t in range(t0, t1):
            lo = max(0, t - len(ACT) + 1)
            ins = self.ins_dev[lo:t + 1][::-1]
            total -= self.isf * float(ins @ ACT[: len(ins)])
            lo = max(0, t - len(CARB) + 1)
            cb = self.carbs[lo:t + 1][::-1]
            total += self.csf * float(cb @ CARB[: len(cb)])
        return total

    def iob_net(self, t):
        """Net insulin on board above basal at minute t (U)."""
        lo = max(0, t - len(IOB) + 1)
        ins = self.ins_dev[lo:t + 1][::-1]
        return float(ins @ IOB[: len(ins)])

    def predict(self, t0):
        F = np.array([[1.0, SLOT], [0.0, 1.0]])
        u = np.array([self.effect(t0 - SLOT, t0), 0.0])
        self.x = F @ self.x + u
        self.P = F @ self.P @ F.T + self.Q

    def innovation(self, y):
        nu = y - self.x[0]
        S = self.P[0, 0] + self.R
        return nu, S

    def update(self, y):
        nu, S = self.innovation(y)
        K = self.P[:, 0] / S
        self.x = self.x + K * nu
        self.P = self.P - np.outer(K, self.P[0, :])

    def resync(self, y):
        self.x = np.array([y, 0.0])
        self.P = np.diag([100.0, 0.01])

    def forecast(self, t0, minutes):
        """Open-loop glucose forecast `minutes` ahead assuming basal from now on."""
        g = self.x[0] + self.x[1] * minutes
        return g + self.effect(t0, t0 + minutes)
