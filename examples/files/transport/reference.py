"""The independent reference for the transport example: log-domain Sinkhorn.

Plain numpy, no SEL, no JAX -- run.py checks the flagship solve against it
and tests/test_transport.py checks a small instance against the same code.
"""
import numpy as np


def sinkhorn(X, Y, a, b, eps, tol=1e-12, iters=100000):
    """Entropic OT by log-domain (max-shifted) Sinkhorn iteration.

    Returns (P, C, iterations): the plan, the squared-distance cost matrix,
    and how many iterations the fixed point took.
    """
    C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    la, lb = np.log(a), np.log(b)

    def lse(M, axis):
        s = M.max(axis=axis, keepdims=True)
        return (s + np.log(np.exp(M - s).sum(axis=axis, keepdims=True))).squeeze(axis)

    f, g = np.zeros(len(a)), np.zeros(len(b))
    for it in range(iters):
        f_new = -eps * lse(lb[None, :] + (g[None, :] - C) / eps, axis=1)
        g_new = -eps * lse(la[:, None] + (f_new[:, None] - C) / eps, axis=0)
        delta = max(np.abs(f_new - f).max(), np.abs(g_new - g).max())
        f, g = f_new, g_new
        if delta < tol:
            break
    P = a[:, None] * b[None, :] * np.exp((f[:, None] + g[None, :] - C) / eps)
    return P, C, it
