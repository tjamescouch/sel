"""The independent solve the spectra are checked against, single-sourced.

With the box bounds inactive (every target here keeps R strictly inside
(0, 1)), the smoothest-metamer problem is an equality-constrained QP with
a closed-form structure: the Euler-Lagrange equation is R''(t) = sum_i
mu_i c_i(t) with natural boundary conditions R'(0) = R'(1) = 0, so R is
an affine combination of the twice-integrated color-matching lobes. Four
scalars (the offset and the three multipliers) satisfy four linear
equations: the three tristimulus constraints and R'(1) = 0. run.py and
tests/test_color.py use exactly this."""
import numpy as np
from scipy.integrate import cumulative_trapezoid

T = np.linspace(0.0, 1.0, 4001)

TARGETS = {
    "coral": (0.18, 0.11, 0.04),
    "sage": (0.10, 0.15, 0.08),
    "slate": (0.08, 0.07, 0.20),
}


def cmfs(t):
    """The three analytic color-matching lobes, as rows (X, Y, Z)."""
    t = np.asarray(t)
    x = 1.05 * np.exp(-((t - 0.68) / 0.13) ** 2) + 0.35 * np.exp(-((t - 0.16) / 0.08) ** 2)
    y = 1.00 * np.exp(-((t - 0.50) / 0.14) ** 2)
    z = 1.70 * np.exp(-((t - 0.18) / 0.10) ** 2)
    return np.array([x, y, z])


def xyz(ts, R):
    """Tristimulus integrals of a sampled reflectance curve."""
    return np.array([np.trapezoid(c * R, ts) for c in cmfs(ts)])


def upsample(target):
    """Smoothest R matching the target: returns (R on T, objective)."""
    c = cmfs(T)
    C = cumulative_trapezoid(c, T, initial=0.0, axis=1)
    D = cumulative_trapezoid(C, T, initial=0.0, axis=1)
    A = np.zeros((4, 4))
    b = np.zeros(4)
    for j in range(3):
        A[j, 0] = np.trapezoid(c[j], T)
        A[j, 1:] = [np.trapezoid(c[j] * D[i], T) for i in range(3)]
        b[j] = target[j]
    A[3, 1:] = C[:, -1]  # R'(1) = 0; R'(0) = 0 holds by construction
    sol = np.linalg.solve(A, b)
    R = sol[0] + sol[1:] @ D
    objective = np.trapezoid((sol[1:] @ C) ** 2, T)
    return R, objective


def srgb(target):
    """Approximate sRGB rendering of a target, for swatches only (the
    lobes are toy CMFs, so this is illustration, not colorimetry)."""
    Yn = np.trapezoid(cmfs(T)[1], T)
    x, y, z = np.asarray(target) / Yn
    m = np.array([[3.2406, -1.5372, -0.4986],
                  [-0.9689, 1.8758, 0.0415],
                  [0.0557, -0.2040, 1.0570]])
    lin = np.clip(m @ (x, y, z), 0.0, 1.0)
    return np.where(lin <= 0.0031308, 12.92 * lin, 1.055 * lin ** (1 / 2.4) - 0.055)
