"""The swarm example: the SEL augmented-Lagrangian solve of the
collision-constrained trajectory problem agrees with scipy's SLSQP on the
same small instance, and the separation constraint is active, not violated."""
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import scipy.optimize as so  # noqa: E402

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "swarm"

N, T, LAM = 8, 24, 2.0
ROT, FRAC = 0.75 * np.pi, 0.46


def instance():
    dmin = FRAC * 2 * np.sin(np.pi / N)
    ang = np.linspace(0, 2 * np.pi, N, endpoint=False)
    P0 = np.stack([np.cos(ang), np.sin(ang)], 1)
    P1 = np.stack([np.cos(ang + ROT), np.sin(ang + ROT)], 1)
    ts = np.linspace(0, 1, T + 1)
    line = (1 - ts)[:, None, None] * P0[None] + ts[:, None, None] * P1[None]
    return P0, P1, line, dmin


def test_swarm_matches_slsqp():
    P0, P1, line, dmin = instance()
    p = sel.Program((EX / "swarm.sel").read_text(),
                    data=dict(P0=P0, P1=P1, dmin2=dmin ** 2 * (1 - np.eye(N)),
                              T1=T + 1, T=T, N=N, lam=LAM))
    w = p.run("traj", start={"p": line})
    assert w.converged
    path = np.asarray(w["p"])

    D = np.sqrt(((path[:, :, None, :] - path[:, None, :, :]) ** 2).sum(-1))
    D += np.eye(N) * 9
    assert D.min() > dmin - 1e-6          # never closer than dmin
    assert abs(D.min() - dmin) < 1e-3     # and the constraint is active
    assert np.abs(path[0] - P0).max() < 1e-8
    assert np.abs(path[-1] - P1).max() < 1e-8

    iu, ju = np.triu_indices(N, 1)

    def unpack(z):
        return np.vstack([P0[None], z.reshape(T - 1, N, 2), P1[None]])

    def obj(z):
        q = unpack(z)
        return (((q[1:] - q[:-1]) ** 2).sum()
                + LAM * ((q[2:] - 2 * q[1:-1] + q[:-2]) ** 2).sum()) / N

    def cons(z):
        q = unpack(z)
        return (((q[:, iu, :] - q[:, ju, :]) ** 2).sum(-1) - dmin ** 2).ravel()

    res = so.minimize(obj, line[1:-1].ravel(), method="SLSQP",
                      constraints=[{"type": "ineq", "fun": cons}],
                      options={"maxiter": 1000, "ftol": 1e-12})
    assert res.success
    assert abs(w.objective - res.fun) < 1e-6 * (1 + res.fun)
