"""The closed forms the three curves are checked against, single-sourced:
the catenary through two pins at a given length, Snell's invariant for a
graded index, and the cycloid through two points -- including the branch
that dips below its destination, which is the optimal one whenever
depth / width < 2 / pi. run.py and tests/test_curves.py use exactly these."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, fsolve


def catenary(slack):
    """y(x) = a cosh((x - 1/2)/a) + c through (0,0) and (1,0) with arc
    length `slack`: returns (a, c, sag, energy)."""
    a = brentq(lambda a: 2.0 * a * np.sinh(0.5 / a) - slack, 1e-3, 50.0)
    c = -a * np.cosh(0.5 / a)
    y = lambda x: a * np.cosh((x - 0.5) / a) + c
    energy = quad(lambda x: y(x) * np.cosh((x - 0.5) / a), 0.0, 1.0)[0]
    return a, c, y(0.5), energy


def catenary_y(slack, xs):
    a, c, _, _ = catenary(slack)
    return a * np.cosh((np.asarray(xs) - 0.5) / a) + c


def snell_spread(xs, y, bend, floor=5e-3):
    """Relative spread of the ray invariant n(y) / sqrt(1 + y'^2) along the
    arcs that are off the road: zero for an exact ray of the graded index."""
    yp = np.gradient(y, xs)
    k = np.exp(bend * y) / np.sqrt(1.0 + yp ** 2)
    free = y > floor
    return float(k[free].std() / k[free].mean())


def cycloid(y0, depth, g=9.81):
    """The cycloid from a cusp on y = 0 through (0, y0) and (1, depth):
    returns (descent time, xs -> y interpolant arrays). For
    depth < 2/pi the right branch passes through its lowest point
    (theta > pi) and comes back up."""
    tB0 = 4.2 if depth < 2.0 / np.pi else 2.0

    def eqs(p):
        a, R, tA, tB = p
        return [a + R * (tA - np.sin(tA)),
                R * (1.0 - np.cos(tA)) - y0,
                a + R * (tB - np.sin(tB)) - 1.0,
                R * (1.0 - np.cos(tB)) - depth]

    sol, info, ier, _ = fsolve(eqs, [-0.01, max(depth / 2, 0.2), 0.4, tB0],
                               full_output=True)
    assert ier == 1 and np.abs(info["fvec"]).max() < 1e-9
    a, R, tA, tB = sol
    T = np.sqrt(R / g) * (tB - tA)
    ts = np.linspace(tA, tB, 800)
    return T, a + R * (ts - np.sin(ts)), R * (1.0 - np.cos(ts))


def cycloid_y(y0, depth, xs, g=9.81):
    _, x_c, y_c = cycloid(y0, depth, g)
    return np.interp(np.asarray(xs), x_c, y_c)
