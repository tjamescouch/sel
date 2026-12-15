"""The independent reference for the swarm example: the same constrained
trajectory problem handed to scipy's SLSQP, plus the shared problem pieces
(the ring instance and the closest-pair distance).

Plain numpy/scipy, no SEL, no JAX -- run.py checks a small instance against
it and tests/test_swarm.py checks the same instance with the same code.
"""
import numpy as np
import scipy.optimize as so


def instance(n, steps, rot, frac, lam=2.0):
    """Ring to rotated ring: the data dict for swarm.sel, the straight-line
    start, dmin, the agents' ring angles and the time grid."""
    dmin = frac * 2 * np.sin(np.pi / n)       # frac of the spacing on the ring
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P0 = np.stack([np.cos(ang), np.sin(ang)], 1)
    P1 = np.stack([np.cos(ang + rot), np.sin(ang + rot)], 1)
    ts = np.linspace(0, 1, steps + 1)
    line = (1 - ts)[:, None, None] * P0[None] + ts[:, None, None] * P1[None]
    data = dict(P0=P0, P1=P1, dmin2=dmin ** 2 * (1 - np.eye(n)),
                T1=steps + 1, T=steps, N=n, lam=lam)
    return data, line, dmin, ang, ts


def pairwise_min(path):
    """The closest pair distance at each time step of a [T+1, n, 2] path."""
    n = path.shape[1]
    D = np.sqrt(((path[:, :, None, :] - path[:, None, :, :]) ** 2).sum(-1))
    return (D + np.eye(n) * 9).min(axis=(1, 2))


def slsqp(P0, P1, line, dmin, lam=2.0):
    """The same objective and distinct-pair constraints, solved by scipy's
    SLSQP from the same straight-line start. Returns the scipy result."""
    steps, n = line.shape[0] - 1, line.shape[1]
    iu, ju = np.triu_indices(n, 1)

    def unpack(z):
        return np.vstack([P0[None], z.reshape(steps - 1, n, 2), P1[None]])

    def obj(z):
        q = unpack(z)
        return (((q[1:] - q[:-1]) ** 2).sum()
                + lam * ((q[2:] - 2 * q[1:-1] + q[:-2]) ** 2).sum()) / n

    def cons(z):
        q = unpack(z)
        return (((q[:, iu, :] - q[:, ju, :]) ** 2).sum(-1) - dmin ** 2).ravel()

    return so.minimize(obj, line[1:-1].ravel(), method="SLSQP",
                       constraints=[{"type": "ineq", "fun": cons}],
                       options={"maxiter": 1000, "ftol": 1e-12})
