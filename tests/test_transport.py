"""The optimal-transport example: the SEL dual solve agrees with an
independent log-domain Sinkhorn fixed point."""
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "transport"
EPS = 0.02


def clouds():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(50, 2))
    Y = np.vstack([rng.normal(size=(30, 2)) * 0.5 + [2.0, 0.6],
                   rng.normal(size=(30, 2)) * 0.5 - [1.0, 1.4]])
    a = np.ones(len(X)) / len(X)
    b = rng.uniform(0.5, 1.5, size=len(Y))
    return X, Y, a, b / b.sum()


def sinkhorn(X, Y, a, b, eps):
    C = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(-1)
    la, lb = np.log(a), np.log(b)

    def lse(M, axis):
        s = M.max(axis=axis, keepdims=True)
        return (s + np.log(np.exp(M - s).sum(axis=axis, keepdims=True))).squeeze(axis)

    f, g = np.zeros(len(a)), np.zeros(len(b))
    for _ in range(50000):
        f_new = -eps * lse(lb[None, :] + (g[None, :] - C) / eps, axis=1)
        g_new = -eps * lse(la[:, None] + (f_new[:, None] - C) / eps, axis=0)
        if max(np.abs(f_new - f).max(), np.abs(g_new - g).max()) < 1e-13:
            f, g = f_new, g_new
            break
        f, g = f_new, g_new
    return a[:, None] * b[None, :] * np.exp((f[:, None] + g[None, :] - C) / eps), C


def test_dual_matches_sinkhorn():
    X, Y, a, b = clouds()
    p = sel.load(EX / "transport.sel",
                 data=dict(X=X, Y=Y, a=a, b=b, eps=EPS,
                           n=float(len(a)), m=float(len(b))))
    w = p.run("plan")
    assert w.converged
    P = np.asarray(p.eval("P"))

    # marginals: the dual's gradient at the optimum. L-BFGS stops at
    # ||g|| <= 1e-6 (1 + |f|), so per-entry residuals up to ~1e-6 are
    # within contract (CI BLAS landed at 1.1e-8 where this laptop saw 1e-10)
    assert np.abs(P.sum(1) - a).max() < 1e-6
    assert np.abs(P.sum(0) - b).max() < 1e-6

    # a dual error delta moves a plan entry by ~delta/eps relatively, and the
    # duals carry the ~1e-6 gradient contract, so ~1e-6/eps = 5e-5 relative is
    # what convergence guarantees (CI landed at 1.8e-6 relative, 45x this
    # laptop) -- 1e-4 of the largest entry still checks four digits
    P_ref, C = sinkhorn(X, Y, a, b, EPS)
    assert np.abs(P - P_ref).max() < 1e-4 * P_ref.max()
    cost_ref = (P_ref * C).sum()
    assert abs(float(p.eval("ot")) - cost_ref) < 1e-6 * cost_ref
