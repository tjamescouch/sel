"""The Maxwell example: the tensor-form least-squares solve agrees with an
independent FDTD (Yee) reference, and the program's eta/epsilon
contractions equal explicit numpy einsums of the solved tensor."""
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "maxwell"

OM = 2 * np.pi * 1.5
SIG = 0.12
TEND = 0.5

EPS = np.zeros((3, 3, 3))
for i, j, k, s in [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1),
                   (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)]:
    EPS[i, j, k] = s
ETA = np.diag([-1.0, 1.0, 1.0])


def fdtd(n=180):
    dx = 1.0 / n
    steps = int(round(TEND / (0.4 * dx)))
    dt = TEND / steps
    xe, yn = (np.arange(n) + 0.5) * dx, np.arange(n + 1) * dx
    gex = np.exp(-((xe[:, None] - 0.5) ** 2 + (yn[None, :] - 0.5) ** 2)
                 / (2 * SIG ** 2))
    Ex, Ey, Bz = np.zeros((n, n + 1)), np.zeros((n + 1, n)), np.zeros((n, n))
    for m in range(steps):
        Bz += dt * ((Ex[:, 1:] - Ex[:, :-1]) / dx - (Ey[1:, :] - Ey[:-1, :]) / dx)
        Ex[:, 1:-1] += dt * ((Bz[:, 1:] - Bz[:, :-1]) / dx
                             - np.sin(OM * (m + 0.5) * dt) * gex[:, 1:-1])
        Ey[1:-1, :] += dt * (-(Bz[1:, :] - Bz[:-1, :]) / dx)
    return dx, dt, Ex, Ey, Bz


def test_maxwell_matches_fdtd_and_einsum():
    p = sel.load(EX / "maxwell.sel",
                 data=dict(om=OM, sg=SIG, Tend=TEND, eta=ETA, eps=EPS))
    w = p.run("em", via="newton disc p: cheb(8, 12, 12) disc q: cheb(8, 12, 12) "
                        "disc r: cheb(8, 12, 12) quad 16")
    assert w.converged

    # the program's index contractions vs numpy einsum, at spot points
    Ffn, Fup, Ftil = w.fn("F"), w.fn("Fup"), w.fn("Ftil")
    for (t, x, y) in [(0.13, 0.35, 0.6), (0.4, 0.52, 0.44)]:
        Fm = np.asarray(Ffn(t, x, y))
        assert np.abs(Fm + Fm.T).max() < 1e-14
        np.testing.assert_allclose(np.asarray(Fup(t, x, y)),
                                   np.einsum("mp,nq,pq->mn", ETA, ETA, Fm),
                                   atol=1e-14)
        np.testing.assert_allclose(np.asarray(Ftil(t, x, y)),
                                   0.5 * np.einsum("mpq,pq->m", EPS, Fm),
                                   atol=1e-14)

    # the field vs the Yee reference
    n = 180
    dx, dt, Ex, Ey, Bz = fdtd(n)
    xe, yn = (np.arange(n) + 0.5) * dx, np.arange(n + 1) * dx
    ye, xn = (np.arange(n) + 0.5) * dx, np.arange(n + 1) * dx
    f1, f2, f3 = (w.fn(nm, grid=True) for nm in ("f1", "f2", "f3"))
    Ex_s = np.asarray(f1(np.full((n, n + 1), TEND),
                         xe[:, None] * np.ones((1, n + 1)),
                         np.ones((n, 1)) * yn[None, :]))
    Ey_s = np.asarray(f2(np.full((n + 1, n), TEND),
                         xn[:, None] * np.ones((1, n)),
                         np.ones((n + 1, 1)) * ye[None, :]))
    Bz_s = -np.asarray(f3(np.full((n, n), TEND - dt / 2),
                          xe[:, None] * np.ones((1, n)),
                          np.ones((n, 1)) * ye[None, :]))
    for a, b in [(Ex_s, Ex), (Ey_s, Ey), (Bz_s, Bz)]:
        assert np.linalg.norm(a - b) / np.linalg.norm(b) < 5e-2
