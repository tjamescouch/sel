"""via root: solve the equality constraints, F(x) = 0, with nothing to minimise."""
from __future__ import annotations
import jax
import jax.numpy as jnp
import numpy as np
from ..values import PRECISION, SelError
from .methods import maybe_jit


def root_solve(F, REQ, n_ineq, x0, label, max_iter=100):
    """Damped Gauss-Newton on the residual itself: an SVD least-squares
    step on the Jacobian, never on J^T J."""
    x = np.asarray(x0, dtype=np.float64)
    if n_ineq:
        raise SelError(f"'{label}': via root solves equations; it has inequality constraints")
    probes = [x] + [x + np.random.default_rng(k).normal(size=x.shape) for k in range(2)]
    if any(float(F(jnp.asarray(q))) != float(F(jnp.asarray(x))) for q in probes):
        raise SelError(f"'{label}': via root needs a constant objective, e.g. @[x] 0 st f(x) = 0")
    r_ = maybe_jit(REQ)
    J_ = maybe_jit(jax.jacfwd(REQ))
    r = np.asarray(r_(x))
    if r.size == 0:
        raise SelError(f"'{label}': via root has no equations to solve")
    it, rank = 0, None
    tol = PRECISION.viol_tol
    for it in range(1, max_iter + 1):
        J = np.asarray(J_(x))
        if not np.all(np.isfinite(J)):
            break
        p, _, rank, _ = np.linalg.lstsq(J, -r, rcond=None)
        n0, t = np.linalg.norm(r), 1.0
        while t > 1e-10:
            rn = np.asarray(r_(x + t * p))
            if np.all(np.isfinite(rn)) and np.linalg.norm(rn) <= (1 - 1e-4 * t) * n0:
                break
            t *= 0.5
        else:
            break
        x, r = x + t * p, rn
        if np.max(np.abs(r)) <= 1e-13 or np.linalg.norm(t * p) <= 1e-12 * (1 + np.linalg.norm(x)):
            break
    # with more equations than unknowns the best point has a residual: say whether this is it
    J = np.asarray(J_(x))
    slope = np.linalg.norm(J.T @ r) / max(np.linalg.norm(J) * np.linalg.norm(r), 1e-300)
    stationary = bool(np.isfinite(slope) and slope <= 1e-6)
    viol = float(np.max(np.abs(r)))
    return jnp.asarray(x), {"iterations": it, "converged": viol <= tol, "grad_norm": 0.0,
                            "violation": viol, "stationary": stationary, "rank": (rank, r.size, x.size)}
