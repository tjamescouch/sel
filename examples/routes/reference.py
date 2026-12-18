"""Independent check for the routes: minimize the weighted-length
functional on a completely different discretization -- a piecewise-linear
path on a uniform grid, segment costs by a 5-point trapezoid along each
segment, scipy's L-BFGS-B. best_route is seeded from each class's own
base path and never sees SEL's answer, its basis, or its quadrature;
polish deliberately starts from a path you hand it (run.py hands it
SEL's), to measure how far descent moves from there.
"""
import numpy as np
from scipy.optimize import minimize

WL = 0.35
HILLS = [(2.6, 0.28, 0.08, 0.018),
         (2.8, 0.56, -0.10, 0.020),
         (2.3, 0.80, 0.04, 0.016)]


def V(x, y):
    return sum(a * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / s)
               for a, cx, cy, s in HILLS)


def V_x(x, y):
    return sum(a * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / s)
               * (-2.0 * (x - cx) / s) for a, cx, cy, s in HILLS)


def V_y(x, y):
    return sum(a * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / s)
               * (-2.0 * (y - cy) / s) for a, cx, cy, s in HILLS)


BASES = {
    "north": lambda x: 2.2 * x * (1.0 - x),
    "south": lambda x: -2.0 * x * (1.0 - x),
    "weave_nsn": lambda x: 2.6 * np.sin(3.0 * np.pi * x) * x * (1.0 - x),
    "weave_sns": lambda x: -2.4 * np.sin(3.0 * np.pi * x) * x * (1.0 - x),
    # where the weave_nsn seed actually lands: over the first hill, under
    # the other two (the N-S-N class is not preserved by smooth descent)
    "ns": lambda x: 2.6 * np.sin(2.0 * np.pi * x) * x * (1.0 - x),
}


def best_route(name, n=600):
    """The class optimum on the piecewise-linear discretization, seeded
    from the class base path."""
    xs = np.linspace(0.0, 1.0, n)

    dx = np.diff(xs)
    # terrain sampled densely ALONG each segment (5-point trapezoid): a
    # midpoint rule lets a grid-scale zigzag smooth the terrain it is
    # scored on, and a node rule lets a segment hop a hill whole -- the
    # quadrature-aliasing lesson, twice, in miniature
    T = np.linspace(0.0, 1.0, 5)
    WT = np.array([0.5, 1.0, 1.0, 1.0, 0.5]); WT = WT / WT.sum()

    def J(inner):
        ys = np.concatenate([[0.0], inner, [0.0]])
        dy = np.diff(ys)
        seg = np.sqrt(dx ** 2 + dy ** 2)
        xt = xs[:-1, None] + np.outer(dx, T)          # (nseg, 5)
        yt = ys[:-1, None] + np.outer(dy, T)
        Wbar = (V(xt, yt) + WL) @ WT
        val = float(np.sum(Wbar * seg))
        gdir = Wbar * dy / seg                        # through the length
        gy = (V_y(xt, yt) * WT) * seg[:, None]        # through the terrain
        g = np.zeros_like(ys)
        g[:-1] += gy @ (1.0 - T) - gdir
        g[1:] += gy @ T + gdir
        return val, g[1:-1]

    r = minimize(J, BASES[name](xs)[1:-1], jac=True, method="L-BFGS-B",
                 options=dict(maxiter=20000, ftol=1e-16, gtol=1e-12))
    ys = np.concatenate([[0.0], r.x, [0.0]])
    return xs, ys


def polish(xs_in, ys_in, n=600):
    """Descend the independent discretization starting from a given path:
    if the path is a genuine local minimum, the polish goes nowhere."""
    xs = np.linspace(0.0, 1.0, n)
    seed = np.interp(xs, xs_in, ys_in)
    name = "__polish__"
    BASES[name] = lambda x: np.interp(x, xs, seed)
    try:
        return best_route(name, n)
    finally:
        del BASES[name]


def cost(xs, ys):
    """The weighted length of a sampled path, by trapezoid."""
    yp = np.gradient(ys, xs)
    return float(np.trapezoid((WL + V(xs, ys)) * np.sqrt(1.0 + yp ** 2), xs))
