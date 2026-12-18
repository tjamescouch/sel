"""The independent reference for the Maxwell example: a Yee FDTD solve,
plus the constant tensors (eta, Levi-Civita) both sides contract with.

Plain numpy, no SEL, no JAX -- run.py checks the flagship solve against it
and tests/test_maxwell.py checks a smaller instance against the same code.
"""
import numpy as np

ETA = np.diag([-1.0, 1.0, 1.0])

EPS = np.zeros((3, 3, 3))     # the Levi-Civita tensor
for _i, _j, _k, _s in [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1),
                       (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)]:
    EPS[_i, _j, _k] = _s


def yee_fdtd(n, tend, om, sig, cfl=0.4):
    """2-D TE Maxwell with an oscillating x-dipole at the centre, leapfrogged
    on the staggered Yee grid with PEC walls.

    Returns (Ex, Ey, Bz, c, v, dt): the three fields at the final time (Bz a
    half step earlier, as the leapfrog has it), the cell-centre and node
    coordinates, and the time step.
    """
    dx = 1.0 / n
    steps = int(round(tend / (cfl * dx)))
    dt = tend / steps
    c, v = (np.arange(n) + 0.5) * dx, np.arange(n + 1) * dx
    gex = np.exp(-((c[:, None] - 0.5) ** 2 + (v[None, :] - 0.5) ** 2)
                 / (2 * sig ** 2))
    Ex, Ey, Bz = np.zeros((n, n + 1)), np.zeros((n + 1, n)), np.zeros((n, n))
    for m in range(steps):
        Bz += dt * ((Ex[:, 1:] - Ex[:, :-1]) / dx - (Ey[1:, :] - Ey[:-1, :]) / dx)
        Ex[:, 1:-1] += dt * ((Bz[:, 1:] - Bz[:, :-1]) / dx
                             - np.sin(om * (m + 0.5) * dt) * gex[:, 1:-1])
        Ey[1:-1, :] += dt * (-(Bz[1:, :] - Bz[:-1, :]) / dx)
    return Ex, Ey, Bz, c, v, dt


def eval_at_yee(f1, f2, f3, n, tend, dt, c, v):
    """Evaluate solved fields (as grid-callables) at the Yee grid's own
    staggered points and times: E at tend, B a half step earlier, Bz = -f3."""
    ones = np.ones
    Ex = np.asarray(f1(np.full((n, n + 1), tend), c[:, None] * ones((1, n + 1)),
                       ones((n, 1)) * v[None, :]))
    Ey = np.asarray(f2(np.full((n + 1, n), tend), v[:, None] * ones((1, n)),
                       ones((n + 1, 1)) * c[None, :]))
    Bz = -np.asarray(f3(np.full((n, n), tend - dt / 2), c[:, None] * ones((1, n)),
                        ones((n, 1)) * c[None, :]))
    return Ex, Ey, Bz
