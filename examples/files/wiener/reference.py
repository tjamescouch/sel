"""The independent side of the Wiener examples, single-sourced: Black-
Scholes price and delta, Merton's fraction, a numpy GBM simulator for
out-of-sample books, and OHLC candles for the chart. run.py and
tests/test_wiener.py check the sel selections against exactly these."""
import numpy as np
from scipy.stats import norm as _nd


def bs(S, t, K=1.0, sig=0.2, Tm=1.0):
    """Black-Scholes (zero rate): (call price, delta) at spot S, time t."""
    tau = np.maximum(Tm - t, 1e-12)
    d1 = (np.log(S / K) + 0.5 * sig ** 2 * tau) / (sig * np.sqrt(tau))
    d2 = d1 - sig * np.sqrt(tau)
    return S * _nd.cdf(d1) - K * _nd.cdf(d2), _nd.cdf(d1)


def merton(mu=0.12, rf=0.02, sig=0.35):
    return (mu - rf) / sig ** 2


def gbm_paths(n, T, sig=0.2, mu=0.0, s0=1.0, seed=11):
    """n martingale (or drifted) GBM paths on T steps: shape (n, T + 1).
    Fresh numpy noise -- nothing shared with sel's sampler."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / T
    steps = 1.0 + mu * dt + sig * np.sqrt(dt) * rng.standard_normal((n, T))
    return np.concatenate([np.full((n, 1), s0), s0 * np.cumprod(steps, axis=1)], axis=1)


def log_growth(f, n, T, mu=0.12, rf=0.02, sig=0.35, seed=5):
    """E[log terminal wealth] at fraction f, by fresh numpy simulation."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / T
    ret = rf * dt + np.asarray(f)[..., None, None] * (
        (mu - rf) * dt + sig * np.sqrt(dt) * rng.standard_normal((n, T)))
    return np.log1p(ret).sum(axis=-1).mean(axis=-1)


def book(paths, hedger, c, K=1.0):
    """Terminal P&L of the hedged book on given paths: collect c, pay the
    call, trade hedger(t, S) at each step. hedger is any vectorised
    (t, S) -> units callable; pass lambda t, S: 0.0 for the naked book."""
    n, T1 = paths.shape
    T = T1 - 1
    pnl = np.full(n, c) - np.maximum(paths[:, -1] - K, 0.0)
    for t in range(T):
        pnl += hedger(t / T, paths[:, t]) * (paths[:, t + 1] - paths[:, t])
    return pnl


def candles(path, buckets=16):
    """Resample one path into OHLC candles: (open, high, low, close) rows."""
    chunks = np.array_split(np.asarray(path), buckets)
    return np.array([[c[0], c.max(), c.min(), c[-1]] for c in chunks])
