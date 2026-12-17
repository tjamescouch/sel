"""The independent side of the PLL example: the same loop in plain
numpy, the signal generator, and the theory curve the search is
compared against. run.py imports everything from here, so each check
has exactly one source of truth."""
import numpy as np

T, M = 200, 128


def signals(noise, seed):
    """128 drifting input phases (random offset, frequency and random
    walk), and the same phases with observation noise added."""
    g = np.random.default_rng(seed)
    theta = (g.uniform(-0.5, 0.5, M)
             + np.cumsum(g.normal(size=(T + 1, M)) * 0.08, 0)
             + np.arange(T + 1)[:, None] * g.normal(size=M) * 0.03)
    return theta, theta + g.normal(size=(T + 1, M)) * noise


def simulate(c, q, theta, y):
    """The loop sel differentiates through, re-run in plain numpy: the
    independent check on every objective sel reports."""
    ph, om, cost = np.zeros(M), np.zeros(M), 0.0
    for t in range(T + 1):
        cost += (1 - np.cos(theta[t] - ph)).mean()
        f = sum(a * np.sin((i + 1) * (y[t] - ph)) for i, a in enumerate(c))
        ph, om = ph + om + f, om + q * f
    return cost / (T + 1)


def theory(noise, n=401):
    """The locally optimal detector for Gaussian phase noise wrapped
    onto the circle: -p'/p for the wrapped density p. The program is
    never given this formula."""
    x = np.linspace(-np.pi, np.pi, n)
    u = x[:, None] + 2 * np.pi * np.arange(-6, 7)
    g = np.exp(-u ** 2 / (2 * noise ** 2))
    p = g.sum(1)
    score = (g * u).sum(1) / p
    return x, p, score


def unit(f, p):
    """Scale a detector to unit energy under the error density p, so
    detectors that differ only by loop gain plot on top of each other."""
    return f / np.sqrt((p / p.sum() * f ** 2).sum())


def pll_objective(k, nz, T=400):
    """pll.sel's tuning loop re-run in plain numpy: the independent
    check on the tune objectives (review F56)."""
    th = 0.8 + 0.05 * np.arange(T + 1)
    ph = np.zeros(T + 1)
    om = np.zeros(T + 1)
    for t in range(1, T + 1):
        d = np.sin(th[t - 1] + nz[t - 1] - ph[t - 1])
        ph[t] = ph[t - 1] + om[t - 1] + k[0] * d
        om[t] = om[t - 1] + k[1] * d
    return float(((th - ph) ** 2).sum() / T)
