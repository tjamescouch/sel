"""Independent references for bec.sel: the L2 norm and Gross-Pitaevskii
energy recomputed by trapezoid rule on a fine grid (no SEL, no quadrature in
common), vortex-core detection, and the topological winding number integral
around each core."""
import numpy as np
from numpy.polynomial import chebyshev as Ch
from scipy.ndimage import minimum_filter

L = 6.0


def cheb_coeffs(fn, deg):
    """Project a function on [-L, L]^2 onto Chebyshev coefficients (by
    the discrete cosine transform on Gauss nodes), for starting
    iterates."""
    k = np.arange(deg + 1)
    pts = np.cos(np.pi * (k + 0.5) / (deg + 1))
    X, Y = np.meshgrid(L * pts, L * pts, indexing="ij")
    F = fn(X, Y)
    M = np.cos(np.pi * np.outer(k + 0.5, k) / (deg + 1)) * 2.0 / (deg + 1)
    A = M.T @ F @ M
    A[0, :] /= 2
    A[:, 0] /= 2
    return A


def grid(n=241):
    xs = np.linspace(-L, L, n)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    return xs, X, Y


def trapz2(F, xs):
    return float(np.trapezoid(np.trapezoid(F, xs, axis=0), xs, axis=0))


def norm_l2(U, V, xs):
    """The constraint, measured with none of the solver's machinery."""
    return trapz2(U**2 + V**2, xs)


def gp_energy(U, V, xs, g, omega):
    """The whole objective again, by finite differences and trapezoid rule:
    an independent check on SEL's spectral derivatives and quadrature."""
    d = xs[1] - xs[0]
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    Ux, Uy = np.gradient(U, d, d)
    Vx, Vy = np.gradient(V, d, d)
    rho = U**2 + V**2
    lz = U * (X * Vy - Y * Vx) - V * (X * Uy - Y * Ux)
    e = 0.5 * (Ux**2 + Uy**2 + Vx**2 + Vy**2) \
        + 0.5 * (X**2 + Y**2) * rho + 0.5 * g * rho**2 - omega * lz
    return trapz2(e, xs)


def find_cores(U, V, xs, rel_max=0.03, r_max=4.2):
    """Vortex cores: deep local minima of |psi|^2 well inside the cloud,
    at a threshold relative to the peak density."""
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    rho = U**2 + V**2
    hit = (rho == minimum_filter(rho, size=9)) & (rho < rel_max * rho.max()) \
        & (X**2 + Y**2 < r_max**2)
    return [(xs[i], xs[j], rho[i, j]) for i, j in np.argwhere(hit)]


def boundary_ratio(U, V):
    """Highest density on the box walls over the peak density: ~0 when
    the box holds the cloud. This is the check that catches a box that
    truncates the condensate (and warps the lattice)."""
    rho = U**2 + V**2
    edge = max(rho[0].max(), rho[-1].max(), rho[:, 0].max(), rho[:, -1].max())
    return float(edge / rho.max())


def winding(ufn, vfn, cx, cy, r=0.25, m=256):
    """(1 / 2 pi) times the circulation of grad arg(psi) on a circle around
    (cx, cy): the quantised topological charge of the vortex."""
    th = np.linspace(0, 2 * np.pi, m + 1)
    lu = np.asarray(ufn(cx + r * np.cos(th), cy + r * np.sin(th)))
    lv = np.asarray(vfn(cx + r * np.cos(th), cy + r * np.sin(th)))
    phi = np.unwrap(np.arctan2(lv, lu))
    return float((phi[-1] - phi[0]) / (2 * np.pi))
