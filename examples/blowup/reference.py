"""Independent SciPy RK45 shooting reference for the self-similar blow-up
eigenvalue family:
    F''(y) - 0.5 * y * F'(y) - lam * F(y) + F(y)^3 = 0
with F(0) = A, F'(0) = 0, F(L) = 0.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root_scalar

L = 3.0
A = 1.2
MODES = [
    ("mode0", (-0.8, 0.0), "mode 0 (zero-crossing)"),
    ("mode1", (0.5, 1.4), "mode 1 (positive bell)"),
    ("mode2", (2.0, 3.0), "mode 2 (hollow-core peak)"),
]


def shoot_end(lam, a=A, length=L):
    sol = solve_ivp(
        lambda y, s: [s[1], 0.5 * y * s[1] + lam * s[0] - s[0] ** 3],
        (0.0, length),
        [a, 0.0],
        rtol=1e-10,
        atol=1e-12,
    )
    return float(sol.y[0, -1])


def exact_mode(bracket, ys, a=A, length=L):
    lam = root_scalar(lambda l: shoot_end(l, a, length), bracket=bracket, xtol=1e-12).root
    sol = solve_ivp(
        lambda y, s: [s[1], 0.5 * y * s[1] + lam * s[0] - s[0] ** 3],
        (0.0, length),
        [a, 0.0],
        t_eval=ys,
        rtol=1e-10,
        atol=1e-12,
    )
    return float(lam), sol.y[0]


def sel_profile(w, ys, a=A, length=L, vname="v"):
    v = w[vname]
    arr = np.asarray(ys, dtype=np.float64)
    if arr.size <= 500:
        vals = np.array([float(v(float(y))) for y in arr.ravel()]).reshape(arr.shape)
    else:
        grid = np.linspace(0.0, length, 401)
        gvals = np.array([float(v(float(y))) for y in grid])
        vals = np.interp(np.clip(arr, 0.0, length), grid, gvals)
    return (1.0 - (arr / length) ** 2) * (a + (arr ** 2) * vals)


def all_modes(lo=-40.0, hi=40.0, step=0.05, a=A, length=L):
    """Every eigenvalue of the ladder in [lo, hi], independently of SEL:
    scan shoot_end for sign changes and root-find each bracket."""
    lams = np.arange(lo, hi + step, step)
    vals = np.array([shoot_end(l, a, length) for l in lams])
    out = []
    for la, lb, fa, fb in zip(lams, lams[1:], vals, vals[1:]):
        if np.isfinite(fa) and np.isfinite(fb) and fa * fb < 0:
            out.append(root_scalar(lambda l: shoot_end(l, a, length),
                                   bracket=(la, lb), xtol=1e-12).root)
    return out
