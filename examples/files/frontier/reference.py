"""The quant desk's closed forms, single-sourced: the synthetic market, the
KKT solution of each min-variance portfolio, the two-fund-theorem frontier,
the tangency portfolio, and an independent scipy solve for the long-only
mandate. run.py and tests/test_frontier.py check the sel program against
exactly these."""
import numpy as np


def instance(n=8, t=2520, seed=7):
    """A 3-factor synthetic market: t days of returns for n assets (percent,
    daily), and the annualized sample moments a desk would actually estimate.
    Returns (mu, S, R): expected returns (decimal / year, so 0.08 is 8%),
    covariance (decimal^2 / year), and the raw daily panel (percent) --
    decimal units keep the variance objective O(1), which is what the
    solver's relative tolerances are written for."""
    rng = np.random.default_rng(seed)
    k = 3
    B = rng.uniform(0.2, 1.2, size=(n, k))             # factor loadings
    fvol = np.array([1.0, 0.6, 0.4])                   # factor vols, % / day
    ivol = rng.uniform(0.3, 0.9, size=n)               # idiosyncratic vols
    drift = rng.uniform(0.03, 0.09, size=n)            # % / day
    F = rng.normal(size=(t, k)) * fvol
    eps = rng.normal(size=(t, n)) * ivol
    R = drift + F @ B.T + eps
    mu = 252.0 * R.mean(axis=0) / 100.0                # decimal / year
    S = 252.0 * np.cov(R.T) / 10000.0                  # decimal^2 / year
    return mu, S, R


def minvar(mu, S, rt):
    """The minimum-variance fully-invested portfolio with expected return rt:
    the KKT system of the equality-constrained QP, solved exactly."""
    n = len(mu)
    one = np.ones(n)
    A = np.zeros((n + 2, n + 2))
    A[:n, :n] = 2.0 * S
    A[:n, n], A[n, :n] = one, one
    A[:n, n + 1], A[n + 1, :n] = mu, mu
    b = np.zeros(n + 2)
    b[n], b[n + 1] = 1.0, rt
    return np.linalg.solve(A, b)[:n]


def frontier_variance(mu, S, rt):
    """The two-fund theorem: along the frontier, variance is this exact
    quadratic in the target return."""
    Si = np.linalg.inv(S)
    one = np.ones(len(mu))
    a, b, c = one @ Si @ one, one @ Si @ mu, mu @ Si @ mu
    rt = np.asarray(rt)
    return (a * rt ** 2 - 2.0 * b * rt + c) / (a * c - b ** 2)


def tangency(mu, S, rf):
    """The maximum-Sharpe fully-invested portfolio: S^-1 (mu - rf), scaled
    to sum to one."""
    w = np.linalg.solve(S, mu - rf)
    return w / w.sum()


def long_only(mu, S, rt):
    """The long-only mandate, solved independently by scipy SLSQP."""
    from scipy.optimize import minimize
    n = len(mu)
    # started from the feasible two-asset mix that hits the target exactly:
    # near the frontier's vertex the equal-weight start strands SLSQP
    i, j = int(np.argmax(mu)), int(np.argmin(mu))
    th = np.clip((rt - mu[j]) / (mu[i] - mu[j]), 0.0, 1.0)
    x0 = np.zeros(n)
    x0[i], x0[j] = th, 1.0 - th
    res = minimize(lambda w: w @ S @ w, x0,
                   jac=lambda w: 2.0 * S @ w, method="SLSQP",
                   bounds=[(0.0, None)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.0},
                                {"type": "eq", "fun": lambda w: w @ mu - rt}],
                   options={"ftol": 1e-12, "maxiter": 500})
    assert res.success, res.message
    return res.x
