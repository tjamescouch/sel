"""The geodesic example: the energy-minimising fan satisfies the geodesic
ODE of the bump metric (scipy solve_bvp with closed-form Christoffels), and
the half-plane fan matches hyperbolic geometry's closed forms."""
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

from scipy.integrate import solve_bvp  # noqa: E402

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "geodesic"

T = 64
AMP, S = 0.55, 0.45


def fan(PA, PB):
    ts = np.linspace(0, 1, T + 1)
    return ts, ((1 - ts)[None, :, None] * PA[:, None]
                + ts[None, :, None] * PB[:, None])


def test_bump_fan_satisfies_geodesic_ode():
    K = 4
    ys = np.linspace(-0.8, 0.8, K)
    PA = np.stack([-1.5 * np.ones(K), ys], 1)
    PB = np.stack([+1.5 * np.ones(K), ys], 1)
    ts, line = fan(PA, PB)
    p = sel.load(EX / "bump.sel",
                 data=dict(Pa=PA, Pb=PB, T1=T + 1, T=T, K=K, amp=AMP, s=S))
    w = p.run("geo", start={"p": line})
    assert w.converged
    path = np.asarray(w["p"])

    def ode(t, z):
        x, y, vx, vy = z
        h = AMP * np.exp(-(x ** 2 + y ** 2) / (2 * S ** 2))
        hx, hy = -x / S ** 2 * h, -y / S ** 2 * h
        hxx = (-1 / S ** 2 + x ** 2 / S ** 4) * h
        hyy = (-1 / S ** 2 + y ** 2 / S ** 4) * h
        hxy = x * y / S ** 4 * h
        quad = hxx * vx ** 2 + 2 * hxy * vx * vy + hyy * vy ** 2
        den = 1 + hx ** 2 + hy ** 2
        return np.vstack([vx, vy, -hx * quad / den, -hy * quad / den])

    for k in range(K):
        def bc(za, zb, k=k):
            return np.array([za[0] - PA[k, 0], za[1] - PA[k, 1],
                             zb[0] - PB[k, 0], zb[1] - PB[k, 1]])
        guess = np.vstack([path[k].T, np.gradient(path[k], ts, axis=0).T])
        sol = solve_bvp(ode, bc, ts, guess, tol=1e-10, max_nodes=40000)
        assert sol.success
        assert np.abs(sol.sol(ts)[:2].T - path[k]).max() < 1e-3


def test_halfplane_fan_matches_closed_forms():
    K = 3
    PA = np.tile([[-1.5, 0.5]], (K, 1))
    PB = np.stack([np.linspace(0.0, 1.5, K), np.linspace(0.4, 1.2, K)], 1)
    ts, line = fan(PA, PB)
    p = sel.load(EX / "halfplane.sel",
                 data=dict(Pa=PA, Pb=PB, T1=T + 1, T=T, K=K))
    w = p.run("geo", start={"p": line})
    assert w.converged
    path = np.asarray(w["p"])

    for k in range(K):
        (xa, ya), (xb, yb) = PA[k], PB[k]
        c = (xb ** 2 + yb ** 2 - xa ** 2 - ya ** 2) / (2 * (xb - xa))
        r = np.hypot(xa - c, ya)
        assert np.abs(np.hypot(path[k, :, 0] - c, path[k, :, 1]) - r).max() < 2e-3

    d = np.arccosh(1 + ((PB[:, 0] - PA[:, 0]) ** 2 + (PB[:, 1] - PA[:, 1]) ** 2)
                   / (2 * PA[:, 1] * PB[:, 1]))
    assert abs(w.objective - (d ** 2).sum() / T) < 1e-3 * (d ** 2).sum() / T
