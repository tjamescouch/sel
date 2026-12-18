"""The optimal-transport example: the SEL dual solve agrees with the
independent log-domain Sinkhorn reference (examples/files/transport/reference.py),
here on a small instance."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "transport"
EPS = 0.02

_spec = importlib.util.spec_from_file_location("transport_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)


def clouds():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(50, 2))
    Y = np.vstack([rng.normal(size=(30, 2)) * 0.5 + [2.0, 0.6],
                   rng.normal(size=(30, 2)) * 0.5 - [1.0, 1.4]])
    a = np.ones(len(X)) / len(X)
    b = rng.uniform(0.5, 1.5, size=len(Y))
    return X, Y, a, b / b.sum()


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
    P_ref, C, _ = reference.sinkhorn(X, Y, a, b, EPS, tol=1e-13, iters=50000)
    assert np.abs(P - P_ref).max() < 1e-4 * P_ref.max()
    cost_ref = (P_ref * C).sum()
    assert abs(float(p.eval("ot")) - cost_ref) < 1e-6 * cost_ref
