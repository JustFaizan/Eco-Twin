"""Eco-Twin synthetic fault-injection simulation (numerical, no hardware).
Generates synthetic accelerometer/current frames, extracts the 6-D feature vector exactly as the
firmware would, trains an integer-path Isolation Forest (T=50, psi=256, depth 8), and evaluates.
"""
import numpy as np, json, math, sys
from math import log2

FS, N = 200.0, 256
DF = FS / N
TF = N / FS  # 1.28 s
PARAM = dict(
    noise_sigma=0.030,        # g, structure-borne shop-floor noise after 94 Hz DLPF
    A_norm=((0.030, 0.060), (0.010, 0.020), (0.005, 0.012)),  # 1X,2X,3X (g)
    I_nom=0.80, I_sigma=0.010,
    unb_mult=(2.5, 7.0),
    mis_A2_mult=(5.0, 12.0), mis_A1_mult=(1.2, 2.0), mis_A3_mult=(2.0, 4.0),
    brg_amp=(0.12, 0.30), brg_fr=70.0, brg_tau=0.02,
    shock_A_med=0.9, shock_A_sig=0.5, shock_tau_med=0.15, shock_tau_sig=0.7, shock_fr=(25.0, 85.0),
)
P = PARAM
HANN = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / (N - 1))
HANN_PW = (HANN ** 2).sum()


def lognorm(rng, med, sig, size):
    return med * np.exp(sig * rng.standard_normal(size))


def base_signal(rng, n, f0nom, scale_sigma=0.12):
    f0 = f0nom * (1 + 0.003 * rng.standard_normal(n))
    t = np.arange(N) / FS
    s = np.exp(scale_sigma * rng.standard_normal(n))
    A = [rng.uniform(*P['A_norm'][k], size=n) * s for k in range(3)]
    ph = rng.uniform(0, 2 * np.pi, size=(3, n))
    return f0, t, A, ph


def render(f0, t, A, ph):
    x = 0
    for k in range(3):
        x = x + A[k][:, None] * np.sin(2 * np.pi * (k + 1) * f0[:, None] * t[None, :] + ph[k][:, None])
    return x


def burst(rng, n, t0, A, tau, fr):
    t = np.arange(N)[None, :] / FS
    d = t - t0[:, None]
    env = np.where(d >= 0, np.exp(-np.clip(d, 0, None) / tau[:, None]), 0.0)
    return A[:, None] * env * np.sin(2 * np.pi * fr[:, None] * d)


def synth(rng, cls, n, f0nom):
    f0, t, A, ph = base_signal(rng, n, f0nom)
    I = P['I_nom'] + P['I_sigma'] * rng.standard_normal(n)
    if cls == 'unbalance':
        A[0] = A[0] * rng.uniform(*P['unb_mult'], size=n)
        I = I + rng.uniform(0.02, 0.05, n)
    elif cls == 'misalign':
        A[1] = A[1] * rng.uniform(*P['mis_A2_mult'], size=n)
        A[0] = A[0] * rng.uniform(*P['mis_A1_mult'], size=n)
        A[2] = A[2] * rng.uniform(*P['mis_A3_mult'], size=n)
        I = I + rng.uniform(0.06, 0.12, n)
    x = render(f0, t, A, ph)
    if cls == 'bearing':
        fb = 3.08 * f0
        K = int(1.2 * fb.max() * TF) + 12
        ab = rng.uniform(*P['brg_amp'], size=n)
        tt = np.arange(N)[None, :] / FS
        xb = np.zeros((n, N))
        for k in range(-3, K - 3):
            tk = (k + 0.4 + rng.uniform(-0.03, 0.03, n)) / fb  # slip jitter
            ak = ab * (1 + 0.3 * rng.standard_normal(n))
            d = tt - tk[:, None]
            m = d >= 0
            xb += np.where(m, ak[:, None] * np.exp(-np.clip(d, 0, None) / P['brg_tau']) *
                           np.sin(2 * np.pi * P['brg_fr'] * d), 0.0)
        x = x + xb
        I = I + rng.uniform(0.01, 0.04, n)
    if cls == 'shock':
        Ash = lognorm(rng, P['shock_A_med'], P['shock_A_sig'], n)
        tau = lognorm(rng, P['shock_tau_med'], P['shock_tau_sig'], n)
        fr = rng.uniform(*P['shock_fr'], size=n)
        t0 = rng.uniform(0, TF, n)
        x = x + burst(rng, n, t0, Ash, tau, fr)
    x = x + P['noise_sigma'] * np.exp(0.1 * rng.standard_normal((n, 1))) * rng.standard_normal((n, N))
    return x, I, f0


def features(x, I):
    """6-D vector [f_p, f_c, x_rms, CF, kurt, I_rms] as computed on the MCU."""
    xd = x - x.mean(axis=1, keepdims=True)
    rms = np.sqrt((xd ** 2).mean(axis=1))
    cf = np.abs(xd).max(axis=1) / rms
    kurt = (xd ** 4).mean(axis=1) / (rms ** 4)
    X = np.fft.rfft(xd * HANN[None, :], axis=1)
    Pk = (np.abs(X) ** 2) / (FS * HANN_PW)
    Pk[:, 1:-1] *= 2
    Pk[:, 0] = 0          # DC excluded
    Pk[:, -1] = 0         # Nyquist bin excluded: centroid sums k=1..N/2-1
    Ppk = Pk.copy(); Ppk[:, 1] = 0   # peak search restricted to k>=2
    kk = np.argmax(Ppk, axis=1)
    fp = kk * DF
    freqs = np.arange(N // 2 + 1) * DF
    fc = (Pk * freqs[None, :]).sum(1) / Pk.sum(1)
    return np.stack([fp, fc, rms, cf, kurt, I], axis=1)


# ---------------- Isolation Forest (integer path-length engine) ----------------
def cfun(n):
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    H = math.log(n - 1) + 0.5772156649
    return 2 * H - 2 * (n - 1) / n


class IForest:
    def __init__(self, T=50, psi=256, depth=8, seed=0):
        self.T, self.psi, self.depth = T, psi, depth
        self.rng = np.random.default_rng(seed)
        self.trees = []

    def _build(self, X):
        # full-array binary tree: node i -> children 2i+1, 2i+2 ; 511 nodes for depth 8
        M = 2 ** (self.depth + 1) - 1
        feat = np.full(M, -1, np.int8)
        thr = np.zeros(M, np.float32)
        leaf = np.zeros(M, np.int16)  # Q4 path length at leaf
        def rec(i, idx, d):
            n = len(idx)
            if d >= self.depth or n <= 1:
                leaf[i] = int(round(16 * (d + cfun(n))))
                return
            Xs = X[idx]
            lo, hi = Xs.min(0), Xs.max(0)
            cand = np.where(hi > lo)[0]
            if len(cand) == 0:
                leaf[i] = int(round(16 * (d + cfun(n))))
                return
            q = self.rng.choice(cand)
            s = self.rng.uniform(lo[q], hi[q])
            feat[i], thr[i] = q, s
            m = Xs[:, q] < s
            rec(2 * i + 1, idx[m], d + 1)
            rec(2 * i + 2, idx[~m], d + 1)
        rec(0, np.arange(len(X)), 0)
        return feat, thr, leaf

    def fit(self, X):
        for _ in range(self.T):
            sub = self.rng.choice(len(X), self.psi, replace=False)
            self.trees.append(self._build(X[sub]))
        return self

    def sum_path_q4(self, X):
        tot = np.zeros(len(X), np.int64)
        ar = np.arange(len(X))
        for feat, thr, leaf in self.trees:
            node = np.zeros(len(X), np.int64)
            for _ in range(self.depth):
                f = feat[node]
                isl = f < 0
                xv = X[ar, np.where(isl, 0, f)]
                nxt = np.where(xv < thr[node], 2 * node + 1, 2 * node + 2)
                node = np.where(isl, node, nxt)
            tot += leaf[node]
        return tot

    def score(self, X):
        Eh = self.sum_path_q4(X) / 16.0 / self.T
        return 2.0 ** (-Eh / cfun(self.psi))


def sim_cycles():
    """Instruction-level cycle model for Xtensa LX6 @240 MHz (nominal, conservative C implementation)."""
    f = 240e6
    fft = dict(window=256 * 6, bitrev=256 * 8, butterflies=1024 * 120, power=129 * 12, overhead=148)
    feat = dict(rms=256 * 10, peak=256 * 5, kurt=256 * 18, fp=128 * 5, fc=128 * 15, irms=512)
    ift = dict(traverse=50 * 87, accum_cmp=18)
    out = {}
    for name, d in [('fft', fft), ('feat', feat), ('if', ift)]:
        c = sum(d.values())
        out[name] = dict(parts=d, cycles=c, us=c / f * 1e6)
    out['total_cycles'] = sum(out[k]['cycles'] for k in ('fft', 'feat', 'if'))
    out['total_ms'] = out['total_cycles'] / f * 1e3
    out['duty'] = out['total_ms'] / (TF * 1e3)
    # worst case IF: every node fetch misses flash cache (+40 cycles) over 9 nodes x 50 trees
    out['if_wcet_cycles'] = out['if']['cycles'] + 50 * 9 * 40
    out['if_wcet_us'] = out['if_wcet_cycles'] / f * 1e6
    return out


if __name__ == '__main__':
    pass
