"""Single source for the aufbau checks: the Coulomb closed form, the
screened-potential parameters, and an independent finite-difference
eigensolver with Richardson extrapolation (the raw O(h^2) values are
visibly wrong for the deep 1s: the variational solve sits 7e-3 BELOW
the n = 16,000 grid, and the extrapolation closes exactly that gap)."""
import numpy as np
from scipy.linalg import eigh_tridiagonal

ZC = 8.0        # nuclear charge seen up close
SC = 1.0        # screening length: V = -(1 + (ZC - 1) exp(-r / SC)) / r


def coulomb(n):
    """E_nl = -1/(2 n^2), independent of l: the accidental degeneracy."""
    return -0.5 / (n * n)


def _fd_once(l, k, n, L):
    r = np.linspace(L / n, L, n)
    h = r[1] - r[0]
    V = -(1.0 + (ZC - 1.0) * np.exp(-r / SC)) / r + l * (l + 1) / (2.0 * r ** 2)
    return eigh_tridiagonal(1.0 / h ** 2 + V, -0.5 / h ** 2 * np.ones(n - 1),
                            select="i", select_range=(0, k - 1))[0]


def fd_levels(l, k, n=24000, L=60.0):
    """The k lowest screened levels at angular momentum l, Richardson-
    extrapolated over the grid spacing (h^2 error): v + (v - v_half)/3."""
    v = _fd_once(l, k, n, L)
    v2 = _fd_once(l, k, n // 2, L)
    return v + (v - v2) / 3.0


def y_l0_sq(l, cos_t):
    """|Y_l0(theta)|^2 up to normalisation, for drawing the clouds."""
    c = np.asarray(cos_t)
    if l == 0:
        return np.ones_like(c)
    if l == 1:
        return c ** 2
    if l == 2:
        return (3.0 * c ** 2 - 1.0) ** 2
    if l == 3:
        return (5.0 * c ** 3 - 3.0 * c) ** 2
    raise ValueError(l)
