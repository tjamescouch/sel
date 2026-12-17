"""The independent side: Newton's exact 1685 solution, parametrized by
the flank slope t = -dy/dr in [1, T], integrated by scipy quadrature.

    r(t) = C (1 + t^2)^2 / t,   C = T / (1 + T^2)^2  (so r(T) = 1)
    r0 = r(1) = 4C,   height = int_1^T t r'(t) dt,
    C_D = r0^2 + int_1^T 2 r(t) / (1 + t^2) r'(t) dt
"""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq


def _rp(t, C):
    return C * (4.0 * t * t * (1 + t * t) - (1 + t * t) ** 2) / (t * t)


def exact(H):
    """(T, r0, C_D) of the exact minimal-resistance body of height H."""
    def height(T):
        C = T / (1 + T * T) ** 2
        return quad(lambda t: t * _rp(t, C), 1.0, T)[0]

    T = brentq(lambda T: height(T) - H, 1.01, 50.0)
    C = T / (1 + T * T) ** 2
    r0 = 4.0 * C
    drag = r0 ** 2 + quad(lambda t: 2 * C * (1 + t * t) / t * _rp(t, C),
                          1.0, T)[0]
    return T, r0, drag


def exact_profile(H, n=600):
    """(r, y) samples of the exact body, flat disk included."""
    T, r0, _ = exact(H)
    C = T / (1 + T * T) ** 2
    ts = np.linspace(1.0, T, n)
    rs = C * (1 + ts * ts) ** 2 / ts
    drop = np.concatenate([[0.0], np.cumsum(
        0.5 * (ts[:-1] + ts[1:]) * np.diff(rs))])
    r_flat = np.linspace(0.0, r0, 60, endpoint=False)
    return (np.concatenate([r_flat, rs]),
            np.concatenate([np.full_like(r_flat, H), H - drop]))


def drag_of_profile(rs, ys):
    """D[y] by quadrature on a sampled profile."""
    yp = np.gradient(ys, rs)
    return float(np.trapezoid(2.0 * rs / (1.0 + yp ** 2), rs))
