"""The last check before a solution is certified: look for a lower point.

The gradient test, the curvature verdict and the cone search each prove a
point optimal under assumptions (well-scaled tolerances, a nonzero curvature
margin, constraints that are walls). When an assumption fails the certificate
is wrong, and every one of those failures has one symptom: a feasible point
right next to the answer with a lower objective. This module looks for one.

A lower point counts only if the objective falls all along the straight
line to it, so a neighbouring basin is not mistaken for a way down.

It is a falsifier, not a prover: finding a lower point refutes the
certificate; not finding one adds no new guarantee. It costs a few hundred
objective evaluations, far less than the solve.
"""
from __future__ import annotations

import numpy as np

RADII = (1e-2, 1e-3, 1e-4, 1e-5)   # relative to the point's own size
RANDOM_DIRECTIONS = 16
MAX_AXES = 64                      # beyond this, sample axes instead of all
DENSE_MAX = 2000                   # unknowns: above this the directions are made
                                   # one at a time (see _lower_point_large)
DROP_REL = 1e-5                    # a drop under this share of the local
                                   # variation is solver precision, not a refutation
ROUNDING = 450                     # units of machine epsilon, relative to |f|: a
                                   # smaller drop is the objective's own rounding


def lower_point(f, residuals, x, *, hessian=None, seed=0, eps=np.finfo(np.float64).eps):
    """A feasible point near x with a clearly lower objective, or None.

    f(z) -> float, the objective in minimisation form.
    residuals(z) -> (eq, ineq), feasible when |eq| ~ 0 and ineq <= 0; None
    for an unconstrained problem.
    eps is the machine epsilon f is computed in. A float32 objective moves
    in steps of about 1e-7 |f|, so a drop of one such step refutes nothing.
    Returns (z, f(z), f(x)) when x is refuted.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size
    if n == 0:
        return None
    fx = float(f(x))
    if not np.isfinite(fx):
        return None
    rng = np.random.default_rng(seed)

    # equalities: step inside their tangent space (exact for linear ones)
    null = None
    J_pinv = None
    if residuals is not None:
        eq0, in0 = (np.atleast_1d(np.asarray(r, dtype=np.float64)) for r in residuals(x))
        eq_slack = float(np.max(np.abs(eq0), initial=0.0))
        in_slack = float(np.max(in0, initial=0.0))
        if eq0.size:
            J = _jacobian(lambda z: np.atleast_1d(np.asarray(residuals(z)[0], dtype=np.float64)), x)
            U, s, Vt = np.linalg.svd(J)
            rank = int(np.sum(s > 1e-10 * max(s[0], 1e-300)))
            null = Vt[rank:]
            if null.shape[0] == 0:
                return None             # the equalities pin the point down
            if rank > 0:
                J_pinv = Vt[:rank].T @ ((1.0 / s[:rank])[:, None] * U[:, :rank].T)

    def feasible(z):
        if residuals is None:
            return True
        eq, ineq = (np.atleast_1d(np.asarray(r, dtype=np.float64)) for r in residuals(z))
        tol = 1e-9 * (1.0 + float(np.max(np.abs(z))))
        return (float(np.max(np.abs(eq), initial=0.0)) <= eq_slack + tol
                and float(np.max(ineq, initial=0.0)) <= in_slack + tol)

    if null is None and n > DENSE_MAX:
        return _lower_point_large(f, feasible, x, fx, rng, seed, eps)

    # directions: the axes (they reach the faces of a box), the flattest
    # curvature directions (where inflections and saddles hide), and random ones
    dims = n if null is None else null.shape[0]
    axes = np.eye(dims)
    if dims > MAX_AXES:
        axes = axes[rng.choice(dims, MAX_AXES, replace=False)]
    dirs = [axes]
    if hessian is not None and null is None:
        H = np.asarray(hessian, dtype=np.float64).reshape(n, n)
        _, Q = np.linalg.eigh(0.5 * (H + H.T))
        dirs.append(Q.T[: min(4, n)])
    dirs.append(rng.normal(size=(RANDOM_DIRECTIONS, dims)))
    D = np.concatenate(dirs)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    if null is not None:
        D = D @ null
    D = np.concatenate([D, -D])

    base = max(float(np.max(np.abs(x))), 1.0)   # 1 in the units the program is written in
    vals, pts = [], []
    for r in RADII:
        for d in D:
            z = x + r * base * d
            if J_pinv is not None:
                for _ in range(3):
                    eq_z = np.atleast_1d(np.asarray(residuals(z)[0], dtype=np.float64))
                    z = z - J_pinv @ eq_z
            if feasible(z):
                fz = float(f(z))
                if np.isfinite(fz):
                    vals.append(fz)
                    pts.append(z)
    if not vals:
        return None
    vals = np.asarray(vals)
    spread = float(np.max(vals) - min(float(np.min(vals)), fx))
    # a lower point counts only if the objective keeps going down on the way
    # there: a probe that jumped a hill into the next basin refutes nothing
    for j in np.argsort(vals)[:20]:
        drop = fx - float(vals[j])
        if not (drop > DROP_REL * spread and drop > ROUNDING * eps * abs(fx)):
            break                       # sorted: no lower candidate is left
        z, slack = pts[j], 1e-3 * drop
        path = ([fx] + [float(f(x + t * (z - x)))
                        for t in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)] + [float(vals[j])])
        if all(b <= a + slack for a, b in zip(path, path[1:])):
            return z, float(vals[j]), fx
    return None

def _lower_point_large(f, feasible, x, fx, rng, seed, eps):
    """The same search for many unknowns: the same radii, MAX_AXES sampled
    axes and RANDOM_DIRECTIONS random directions, both ways along each, so
    the cost is the same few hundred evaluations at any size. Directions are
    made one at a time and candidate points are rebuilt, not kept, so memory
    stays at a few vectors."""
    n = x.size
    axes = rng.choice(n, MAX_AXES, replace=False)

    def direction(k):
        if k < MAX_AXES:
            d = np.zeros(n)
            d[axes[k]] = 1.0
            return d
        d = np.random.default_rng([seed, k]).normal(size=n)
        return d / np.linalg.norm(d)

    base = max(float(np.max(np.abs(x))), 1.0)
    count = MAX_AXES + RANDOM_DIRECTIONS

    def point(r, k, way):
        return x + way * r * base * direction(k)

    vals, where = [], []
    for r in RADII:
        for k in range(count):
            for way in (1.0, -1.0):
                z = point(r, k, way)
                if feasible(z):
                    fz = float(f(z))
                    if np.isfinite(fz):
                        vals.append(fz)
                        where.append((r, k, way))
    if not vals:
        return None
    vals = np.asarray(vals)
    spread = float(np.max(vals) - min(float(np.min(vals)), fx))
    for j in np.argsort(vals)[:20]:
        drop = fx - float(vals[j])
        if not (drop > DROP_REL * spread and drop > ROUNDING * eps * abs(fx)):
            break
        z, slack = point(*where[j]), 1e-3 * drop
        path = ([fx] + [float(f(x + t * (z - x)))
                        for t in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)] + [float(vals[j])])
        if all(b <= a + slack for a, b in zip(path, path[1:])):
            return z, float(vals[j]), fx
    return None


def _jacobian(g, x, h=1e-7):
    g0 = g(x)
    J = np.empty((g0.size, x.size))
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h * (1.0 + abs(x[i]))
        J[:, i] = (g(x + e) - g(x - e)) / (2 * e[i])
    return J
