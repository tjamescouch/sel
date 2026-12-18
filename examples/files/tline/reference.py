"""Independent references for examples/files/tline, all in normalized units
(eps = mu = 1, Z0 = 1, beta = 1 where a lossless line appears).

- Coax: the closed forms C = 2 pi / ln(b/a), L = ln(b/a) / (2 pi), and
  Z0 = sqrt(L/C); ETA0 converts to ohms for the caption.
- Lossy line: the exact two-wave solution and the tanh impedance
  transformation.
- Stub match: every Smith-chart solution (d, ls) on the principal branch,
  by bracketing Re y(d) = 1 and reading the stub length off cot(ls) = Im y.
- Fano: the band's rigorous worst-case floor exp(-pi / (c B)) -- if any
  network held |Gamma| below it across the whole band, the band integral
  alone would exceed Fano's total budget pi / c -- and an independent
  multi-start Nelder-Mead solve of the same minimax.
"""
import numpy as np
from scipy.optimize import brentq, minimize

ETA0 = 376.730313668          # ohms, the impedance of free space

# ---- coax geometry
A_IN, B_OUT = 1.0, 3.0

# ---- lossy line (per-unit-length R L G C at om, length, load)
OM, R, L, G, C, LEN = 1.0, 0.3, 1.0, 0.05, 1.0, 2.0
ZLOAD = 0.5 + 0.4j

# ---- stub-match load (lossless line, Z0 = 1, beta = 1)
ZMATCH = 0.4 + 0.9j

# ---- Fano problem (parallel RC load g = 1, c; band in om)
CLOAD = 2.0
BAND = np.linspace(0.5, 1.5, 41)


def coax_closed_forms():
    lr = np.log(B_OUT / A_IN)
    return 2 * np.pi / lr, lr / (2 * np.pi)      # C, L per unit length


def line_params():
    zs = R + 1j * OM * L
    yp = G + 1j * OM * C
    return np.sqrt(zs * yp), np.sqrt(zs / yp)    # gamma, Z0 (complex)


def line_profile(z):
    """Exact V(z), I(z) with V(0) = 1."""
    gam, Z0 = line_params()
    GL = (ZLOAD - Z0) / (ZLOAD + Z0)
    s = GL * np.exp(-2 * gam * LEN)
    amp = 1.0 / (1 + s)
    V = amp * (np.exp(-gam * z) + s * np.exp(gam * z))
    I = amp / Z0 * (np.exp(-gam * z) - s * np.exp(gam * z))
    return V, I


def line_zin():
    gam, Z0 = line_params()
    t = np.tanh(gam * LEN)
    return Z0 * (ZLOAD + Z0 * t) / (Z0 + ZLOAD * t)


def gamma_load():
    return (ZMATCH - 1) / (ZMATCH + 1)


def y_toward_generator(d):
    Gm = gamma_load() * np.exp(-2j * d)
    return (1 - Gm) / (1 + Gm)


def stub_solutions():
    """All (d, ls) on d in (0, pi): the Smith chart's answers."""
    grid = np.linspace(0.01, np.pi, 2000)
    vals = [y_toward_generator(d).real - 1 for d in grid]
    out = []
    for k in range(len(grid) - 1):
        if vals[k] * vals[k + 1] < 0:
            d = brentq(lambda t: y_toward_generator(t).real - 1,
                       grid[k], grid[k + 1])
            ls = np.arctan2(1.0, y_toward_generator(d).imag) % np.pi
            out.append((d, ls))
    return out


def ladder_gamma(L1, C2, L3, om=None):
    om = BAND if om is None else om
    yL = 1 + 1j * CLOAD * om
    z1 = 1 / yL + 1j * om * L1
    y2 = 1 / z1 + 1j * om * C2
    z3 = 1 / y2 + 1j * om * L3
    return np.abs((z3 - 1) / (z3 + 1))


def fano_floor():
    return np.exp(-np.pi / (CLOAD * (BAND[-1] - BAND[0])))


def fano_budget():
    return np.pi / CLOAD


def minimax_reference(starts=60, seed=0):
    """The same minimax by multi-start Nelder-Mead: an independent solver."""
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(starts):
        r = minimize(lambda p: float(np.max(ladder_gamma(*np.abs(p)) ** 2)),
                     rng.uniform(0.0, 2.0, 3), method="Nelder-Mead",
                     options={"maxiter": 4000, "xatol": 1e-10, "fatol": 1e-12})
        if best is None or r.fun < best.fun:
            best = r
    return float(best.fun), np.abs(best.x)
