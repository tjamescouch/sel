"""The eigen path: ground states as generalized eigenproblems.

A selection of the shape

    @[v] quadratic(v)  st  quadratic_norm(v) = 1  [, linear(v) = 0 ...]

is, after discretization, exactly the generalized symmetric eigenproblem
A x = lambda B x restricted to the null space of the linear constraints:
the Rayleigh quotient's minimum over the discrete space. An iterative
solver walks toward that minimum; an eigensolve just takes it, globally,
with no starting point, no line search, and no gradient bar to stall
under -- the class every quantum ground state on the examples page
belongs to (and every excited state too: its orthogonality constraints
are homogeneous linear in the unknown).

via eigen is explicit and honest about its shape requirements: the
objective must be purely quadratic in the unknown's coefficients (no
constant, no linear, no higher terms -- each is probed, not assumed),
the constraints must be exactly one positive unit-norm quadratic plus
any number of homogeneous linear equalities, and anything else is
refused with the reason, never silently approximated.

The solve itself: project out the linear constraints (null-space basis
Z), whiten the norm form B (its numerically null directions are DROPPED
and reported -- a nearly degenerate basis is a fact about the
discretization the witness must surface, not hide), and take the lowest
eigenpair of the whitened operator. The returned x satisfies the norm
constraint to machine precision by construction.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla

from ..values import SelError

# dense assembly: n^2 Hessian entries and an O(n^3) eigensolve -- a
# 2048-coefficient basis is ~34 MB and well under a second of LAPACK
EIGEN_DENSE_MAX = 2048


def _shape_error(label, what):
    return SelError(
        f"'{label}': via eigen solves @[v] quadratic(v) st quadratic_norm(v) = 1 "
        f"(plus homogeneous linear equalities such as orthogonality to an "
        f"earlier state), but {what}; use lbfgs or newton for this program")


def eigen_solve(F, REQ, n_ineq, x0, label):
    """Assemble A, B and the linear rows from F and the equality residuals,
    verify the quadratic shape by probing, and return (x, info)."""
    n = int(np.asarray(x0).size)
    if n == 0:
        raise _shape_error(label, "there is nothing to choose (0 unknowns)")
    if n > EIGEN_DENSE_MAX:
        raise SelError(
            f"'{label}': via eigen assembles dense matrices and {n} unknowns "
            f"is past its {EIGEN_DENSE_MAX} limit; use lbfgs >> newton")
    if n_ineq:
        raise _shape_error(label, "it has inequality constraints")
    z = jnp.zeros((n,), dtype=jnp.float64)

    # ---- the objective: f(x) = 1/2 x^T A x, verified not assumed
    f0 = float(F(z))
    g0 = np.asarray(jax.grad(F)(z), dtype=np.float64)
    A = np.asarray(jax.hessian(F)(z), dtype=np.float64)
    A = 0.5 * (A + A.T)
    sA = float(np.max(np.abs(A))) if A.size else 0.0
    if sA == 0.0 or not np.isfinite(sA):
        raise _shape_error(label, "its objective has no quadratic part at all")
    if abs(f0) > 1e-9 * sA:
        raise _shape_error(label, f"its objective has a constant part (f(0) = {f0:g})")
    if float(np.max(np.abs(g0))) > 1e-9 * sA:
        raise _shape_error(label, "its objective has a linear part (grad f(0) is not 0)")
    key = jax.random.PRNGKey(0)
    for k in range(2):
        xp = jax.random.normal(jax.random.fold_in(key, k), (n,), dtype=jnp.float64)
        fq = 0.5 * float(xp @ (A @ xp))
        if abs(float(F(xp)) - fq) > 1e-8 * (1.0 + abs(fq)):
            raise _shape_error(label, "its objective is not quadratic "
                                      "(cubic or higher terms survive the probe)")

    # ---- the constraints: one unit norm, the rest homogeneous linear
    r0 = np.atleast_1d(np.asarray(REQ(z), dtype=np.float64))
    m = r0.size
    if m == 0:
        raise _shape_error(label, "it has no constraints, so the minimum is v = 0; "
                                  "eigen needs the unit norm st <quadratic> = 1")
    J0 = np.atleast_2d(np.asarray(jax.jacobian(REQ)(z), dtype=np.float64)).reshape(m, n)
    Hc = np.asarray(jax.hessian(REQ)(z), dtype=np.float64).reshape(m, n, n)
    for k in range(2):
        xp = jax.random.normal(jax.random.fold_in(key, 7 + k), (n,), dtype=jnp.float64)
        rq = 0.5 * np.einsum("i,mij,j->m", np.asarray(xp), Hc, np.asarray(xp)) \
            + J0 @ np.asarray(xp) + r0
        rp = np.atleast_1d(np.asarray(REQ(xp), dtype=np.float64))
        if float(np.max(np.abs(rp - rq))) > 1e-8 * (1.0 + float(np.max(np.abs(rq)))):
            raise _shape_error(label, "a constraint is not quadratic in the unknown")

    B, rows = None, []
    for i in range(m):
        Hi = 0.5 * (Hc[i] + Hc[i].T)
        hn, jn = float(np.max(np.abs(Hi))), float(np.max(np.abs(J0[i])))
        scale = max(hn, jn, 1e-300)
        if hn <= 1e-9 * scale and abs(r0[i]) <= 1e-9 * max(jn, 1e-300):
            rows.append(J0[i])                      # homogeneous linear
        elif jn <= 1e-9 * scale and r0[i] < 0.0:
            Bi = Hi / (2.0 * (-r0[i]))              # x^T Bi x = 1
            if B is not None:
                raise _shape_error(label, "it has two quadratic norm constraints; "
                                          "eigen takes exactly one")
            B, norm_i = Bi, i
        else:
            raise _shape_error(
                label, f"constraint {i + 1} is neither a homogeneous linear equality "
                       f"nor a positive unit norm (value at 0: {r0[i]:g})")
    if B is None:
        raise _shape_error(label, "none of its constraints is a unit norm "
                                  "st <quadratic> = 1")

    # ---- project, whiten, solve
    Z = sla.null_space(np.vstack(rows)) if rows else np.eye(n)
    if Z.shape[1] == 0:
        raise _shape_error(label, "the linear constraints leave no freedom")
    Ap = Z.T @ A @ Z
    Bp = Z.T @ B @ Z
    Ap, Bp = 0.5 * (Ap + Ap.T), 0.5 * (Bp + Bp.T)
    S, U = np.linalg.eigh(Bp)
    smax = float(S[-1]) if S.size else 0.0
    if smax <= 0.0:
        raise _shape_error(label, "the norm form is not positive on the feasible space")
    keep = S > max(Z.shape[1] * np.finfo(np.float64).eps, 1e-14) * smax
    dropped = int(np.sum(~keep))
    if not bool(np.any(keep)):
        raise _shape_error(label, "the norm form is numerically zero")
    W = U[:, keep] / np.sqrt(S[keep])
    M = W.T @ Ap @ W
    M = 0.5 * (M + M.T)
    lam, V = np.linalg.eigh(M)       # F is sign-folded: the minimum is always wanted
    lam0 = float(lam[0])
    y = W @ V[:, 0]
    x = Z @ y
    j = int(np.argmax(np.abs(x)))
    if x[j] < 0:                     # deterministic sign for the eigenvector
        x = -x
    # an eigenvector's scale is free and the constraint is exactly
    # quadratic, so a closing rescale satisfies the unit norm to machine
    # precision -- in the residual's own arithmetic, which can differ
    # from the assembled B by O(eps * cond)
    for _ in range(2):
        rx = float(np.atleast_1d(np.asarray(REQ(jnp.asarray(x))))[norm_i])
        q = rx / (-r0[norm_i]) + 1.0
        if np.isfinite(q) and q > 0.0:
            x = x / np.sqrt(q)

    resid = float(np.linalg.norm(Ap @ y - lam0 * (Bp @ y)))
    # the backward error of the generalized eigenpair: resid relative to
    # (|A| + |lambda| |B|) |y|, the standard yardstick -- a residual
    # measured against |Ap y| alone collapses when the whitened vector
    # is large with cancellation (condition ~1e12), failing exact pairs
    rscale = ((float(np.linalg.norm(Ap)) + abs(lam0) * float(np.linalg.norm(Bp)))
              * float(np.linalg.norm(y)) + 1e-300)
    gap = float(lam[1] - lam[0]) if lam.size > 1 else np.inf
    info = {
        "converged": bool(np.isfinite(lam0) and resid <= 1e-10 * rscale),
        "iterations": 1,
        "grad_norm": resid,
        "eigen": {"n": n, "free": int(Z.shape[1]), "linear": len(rows),
                  "dropped": dropped,
                  "cond": float(smax / np.min(S[keep])),
                  "gap": gap, "scale": abs(lam0) + 1e-300},
    }
    return np.asarray(x, dtype=np.float64), info


def eigen_note(info) -> tuple[str, list]:
    """The witness note and caveat slugs for an eigen solve."""
    e = info["eigen"]
    note = ("generalized eigensolve: the discrete quadratic forms are assembled "
            f"and the lowest eigenpair taken -- the global optimum of the "
            f"discretized problem ({e['n']} coefficients"
            + (f", {e['linear']} linear constraints projected out" if e["linear"] else "")
            + ")")
    caveats = []
    if e["dropped"]:
        note += (f"; the norm form has {e['dropped']} numerically null "
                 f"direction(s) (condition {e['cond']:.1e}), dropped from the "
                 "basis -- the discretization is nearly degenerate there")
        caveats.append("numerically null norm directions")
    if e["gap"] <= 1e-9 * e["scale"]:
        note += ("; the lowest eigenvalue is numerically degenerate -- the "
                 "reported state is one member of its eigenspace")
        caveats.append("degenerate ground eigenspace")
    return note, caveats
