"""The independent side of the convection example: plain numpy and scipy, no sel.

* onset: the same stability problem as a two-field Chebyshev collocation
  eigenproblem (sel's is a Galerkin quotient on a different basis), the closed
  form for two free surfaces, and the textbook critical values;
* rolls: the heat carried by the flow, 1 + <w theta>, by Gauss quadrature. It
  equals the wall gradient of temperature only for a true steady solution;
* the published Nusselt numbers the rolls are held to.
"""
import numpy as np
import scipy.linalg
from numpy.polynomial import chebyshev, legendre

# critical Rayleigh number and wavenumber: Chandrasekhar, Hydrodynamic and
# Hydromagnetic Stability (1961), section 15
CRITICAL = {"rigid": (1707.762, 3.117), "half": (1100.650, 2.682),
            "free": (27 * np.pi ** 4 / 4, np.pi / np.sqrt(2))}

# Nusselt numbers of steady rolls between rigid plates at wavenumber 3.117, Pr = 0.71,
# as tabulated by McCurdy (arXiv 2610.31364, tables 5 and 6); the second column is
# Clever and Busse, J. Fluid Mech. 65, 625 (1974), as quoted there
NUSSELT = {2000: (1.2105, 1.212), 3000: (1.6602, 1.663), 5000: (2.1103, 2.116), 10000: (2.6525, 2.661)}
K = 3.117


def free_free(a):
    """Ra at which a disturbance of wavenumber a first grows, two free surfaces."""
    return (np.pi ** 2 + a ** 2) ** 3 / a ** 2


def _cheb(n):
    """Chebyshev points on [0, 1] and the differentiation matrix there."""
    x = np.cos(np.pi * np.arange(n + 1) / n)
    c = np.r_[2.0, np.ones(n - 1), 2.0] * (-1.0) ** np.arange(n + 1)
    dx = x[:, None] - x[None, :] + np.eye(n + 1)
    D = np.outer(c, 1 / c) / dx
    D -= np.diag(D.sum(1))
    return (x + 1) / 2, 2 * D


def onset(a, kind, n=40):
    """The lowest Ra at which wavenumber a is unstable, by collocation of
        (D^2 - a^2)^2 w = Ra a^2 th,   (D^2 - a^2) th = -w
    with th = w = 0 at both surfaces, and w' = 0 at a solid plate or w'' = 0
    at a free one. kind: rigid (two plates), half (plate below), free."""
    z, D = _cheb(n)
    eye = np.eye(n + 1)
    D2 = D @ D
    lap = D2 - a * a * eye
    zero = np.zeros_like(eye)
    L = np.block([[lap @ lap, zero], [eye, lap]])
    M = np.block([[zero, a * a * eye], [zero, zero]])
    top, bottom = 0, n                                  # z = 1 and z = 0
    stress = {"rigid": (D, D), "half": (D2, D), "free": (D2, D2)}[kind]
    rows = [(top, eye[top], 0), (bottom, eye[bottom], 0),                 # w = 0
            (top + 1, stress[0][top], 0), (bottom - 1, stress[1][bottom], 0),
            (top, eye[top], 1), (bottom, eye[bottom], 1)]                 # th = 0
    for r, row, field in rows:
        r += field * (n + 1)
        L[r], M[r] = 0.0, 0.0
        L[r, field * (n + 1):(field + 1) * (n + 1)] = row
    vals = scipy.linalg.eigvals(L, M)
    vals = vals[np.isfinite(vals) & (np.abs(vals.imag) < 1e-6 * np.abs(vals.real)) & (vals.real > 1)]
    return float(vals.real.min())


def basis(n, z):
    """T_i(2z - 1) for i < n, as rows."""
    return np.array([chebyshev.chebval(2 * z - 1, np.eye(n)[i]) for i in range(n)])


def flux(A, B, k):
    """1 + <w theta>, the heat the flow carries plus conduction, by Gauss quadrature."""
    x, wt = legendre.leggauss(60)
    z, n, m = (x + 1) / 2, A.shape[1], np.arange(len(A))
    T = basis(n, z)
    w = -(m * k)[:, None] * (A @ (z ** 2 * (1 - z) ** 2 * T))
    return 1 + ((w * (B @ (z * (1 - z) * T)))[1:].sum(0) / 2 * wt / 2).sum()


def fields(A, B, k, x, z):
    """Stream function and temperature on the grid x by z, from the coefficients."""
    n, m = A.shape[1], np.arange(len(A))
    T = basis(n, z)
    psi = np.sin(np.outer(x, m * k)) @ A @ (z ** 2 * (1 - z) ** 2 * T)
    temp = 1 - z + np.cos(np.outer(x, m * k)) @ B @ (z * (1 - z) * T)
    return psi.T, temp.T
