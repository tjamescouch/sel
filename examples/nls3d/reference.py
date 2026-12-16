"""Independent SciPy shooting reference for the 3D supercritical cubic NLS
self-similar collapse profile.

The profile Q(y) = u(y) + i w(y) and the two nonlinear eigenvalues (peak
amplitude A = Q(0), collapse rate b) satisfy

    Q'' + (2/y) Q' - Q + i b (Q + y Q') + |Q|^2 Q = 0,
    Q'(0) = 0,  Im Q(0) = 0,
    L Q'(L) + (1 + i/b) Q(L) = 0          (outgoing radiation),

which in real variables reads

    u'' = -(2/y) u' + u + b (w + y w') - (u^2 + w^2) u
    w'' = -(2/y) w' + w - b (u + y u') - (u^2 + w^2) w.

Shooting: integrate from a series start at y0 (u = A + A(1-A^2)/6 y^2,
w = -bA/6 y^2 regularise the 2/y term) and root-find (A, b) on the two
radiation residuals at L. Each branch is an isolated root; the root-finder
starts from the branch's SEL witness, so agreement is a genuine two-method
check of the same branch.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import root

Y0 = 1e-6

# (name, L, A0, b0, label): the SEL start of each discovered branch
BRANCHES = [
    ("ground", 10.0, 1.88, 0.92, 1.0, "ground $Q_{1,0}$"),
    ("branch1", 12.0, 0.85, 0.33, 1.0, "excited branch"),
    ("branch2", 12.0, 1.00, 0.25, 0.0, "multi-oscillation branch"),
]


def rhs(y, s, b):
    u, du, w, dw = s
    r2 = u * u + w * w
    return [du,
            -(2.0 / y) * du + u + b * (w + y * dw) - r2 * u,
            dw,
            -(2.0 / y) * dw + w - b * (u + y * du) - r2 * w]


def integrate(A, b, length, ys=None):
    a2 = A * (1.0 - A * A) / 6.0
    b2 = -b * A / 6.0
    s0 = [A + a2 * Y0 ** 2, 2.0 * a2 * Y0, b2 * Y0 ** 2, 2.0 * b2 * Y0]
    sol = solve_ivp(rhs, (Y0, length), s0, args=(b,), t_eval=ys,
                    rtol=1e-11, atol=1e-13, dense_output=ys is None)
    return sol


def radiation_residual(params, length):
    A, b = params
    s = integrate(A, b, length).y[:, -1]
    u, du, w, dw = s
    return [length * du + u - w / b,
            length * dw + w + u / b]


def shoot(A_init, b_init, length):
    """(A, b) refined by shooting from the given start; raises if no root."""
    r = root(radiation_residual, [A_init, b_init], args=(length,),
             method="hybr", tol=1e-12)
    if not r.success:
        raise RuntimeError(f"shooting did not converge from ({A_init}, {b_init}): {r.message}")
    return float(r.x[0]), float(r.x[1])


def profile(A, b, length, ys):
    """(u, w) of the shooting solution on ys (ys[0] must be >= Y0)."""
    sol = integrate(A, b, length, ys=np.asarray(ys, dtype=np.float64))
    return sol.y[0], sol.y[2]


def sel_profile(w, length, ys, d):
    """(u, w) of the SEL witness on ys, under the same ansatz the program
    declares."""
    ys = np.asarray(ys, dtype=np.float64)
    A = float(w["A"])
    f = np.asarray(w["f"](ys), dtype=np.float64)
    g = np.asarray(w["g"](ys), dtype=np.float64)
    return A / (1 + d * ys**2 / 4) + (ys / length) ** 2 * f, (ys / length) ** 2 * g
