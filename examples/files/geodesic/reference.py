"""The independent reference for the geodesic example: the geodesic ODE of
the bump metric with its closed-form Christoffels (checked via scipy's
solve_bvp), and the Poincare half-plane's closed forms.

Plain numpy/scipy, no SEL, no JAX -- run.py checks the flagship fans against
it and tests/test_geodesic.py checks small fans against the same code.
"""
import numpy as np
from scipy.integrate import solve_bvp


def bump_ode(amp, s):
    """The geodesic equation of the graph metric g = I + grad h grad h' for
    the Gaussian hill h, with its closed-form Christoffels:
    Gamma^c_ab = h_c h_ab / (1 + |grad h|^2)."""

    def ode(t, z):
        x, y, vx, vy = z
        h = amp * np.exp(-(x ** 2 + y ** 2) / (2 * s ** 2))
        hx, hy = -x / s ** 2 * h, -y / s ** 2 * h
        hxx = (-1 / s ** 2 + x ** 2 / s ** 4) * h
        hyy = (-1 / s ** 2 + y ** 2 / s ** 4) * h
        hxy = x * y / s ** 4 * h
        quad = hxx * vx ** 2 + 2 * hxy * vx * vy + hyy * vy ** 2
        den = 1 + hx ** 2 + hy ** 2
        return np.vstack([vx, vy, -hx * quad / den, -hy * quad / den])

    return ode


def bvp_gap(ode, ts, path, pa, pb, tol=1e-10):
    """How far one solved curve sits from scipy's solve_bvp on the geodesic
    ODE, seeded with the curve itself (the bump admits several geodesics per
    endpoint pair -- lensing multiplicity -- so the seed picks the branch)."""

    def bc(za, zb):
        return np.array([za[0] - pa[0], za[1] - pa[1],
                         zb[0] - pb[0], zb[1] - pb[1]])

    guess = np.vstack([path.T, np.gradient(path, ts, axis=0).T])
    sol = solve_bvp(ode, bc, ts, guess, tol=tol, max_nodes=40000)
    assert sol.success
    return np.abs(sol.sol(ts)[:2].T - path).max()


def halfplane_circle(pa, pb):
    """The circle centred on the boundary through two half-plane points --
    the exact geodesic's support."""
    (xa, ya), (xb, yb) = pa, pb
    c = (xb ** 2 + yb ** 2 - xa ** 2 - ya ** 2) / (2 * (xb - xa))
    return c, np.hypot(xa - c, ya)


def halfplane_distance(PA, PB):
    """The exact hyperbolic distances between paired rows of PA and PB."""
    return np.arccosh(1 + ((PB[:, 0] - PA[:, 0]) ** 2 + (PB[:, 1] - PA[:, 1]) ** 2)
                      / (2 * PA[:, 1] * PB[:, 1]))
