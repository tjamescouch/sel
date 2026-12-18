"""Closed forms for the catenoid between unit rings at z = +-H/2.

The minimal surface of revolution is r(z) = c cosh(z / c) with
c cosh(H / (2c)) = 1. That equation has two roots below the existence
limit H_c (the larger c is the stable, shallower catenoid) and none
above it; H_c is the tangency point. The area is

    A(H) = 2 pi c (H / 2 + (c / 2) sinh(H / c)),

and the Goldschmidt exchange H_g is where A crosses the two-disk area
2 pi (two unit disks, area pi each).
"""
import numpy as np
from scipy.optimize import brentq, minimize_scalar

TWO_DISKS = 2.0 * np.pi


def _g(c, H):
    return c * np.cosh(H / (2.0 * c)) - 1.0


def catenoid_c(H):
    """The stable (larger) root of c cosh(H/(2c)) = 1."""
    m = minimize_scalar(lambda c: _g(c, H), bounds=(1e-3, 1.0), method="bounded")
    if _g(m.x, H) > 0:
        raise ValueError(f"no catenoid exists at H={H}")
    return brentq(lambda c: _g(c, H), m.x, 1.0)


def area_exact(H):
    c = catenoid_c(H)
    return 2.0 * np.pi * c * (H / 2.0 + (c / 2.0) * np.sinh(H / c))


def profile_exact(H, ts):
    """r at t in [-1, 1], z = t H / 2."""
    c = catenoid_c(H)
    return c * np.cosh(np.asarray(ts) * H / (2.0 * c))


def existence_limit():
    """H_c: the largest H with a catenoid (tangency of the c-equation)."""
    def depth(H):
        m = minimize_scalar(lambda c: _g(c, H), bounds=(1e-3, 1.0),
                            method="bounded")
        return _g(m.x, H)
    return brentq(depth, 1.0, 1.6, xtol=1e-10)


def goldschmidt_exchange():
    """H_g: where the catenoid's area crosses the two disks' 2 pi."""
    return brentq(lambda H: area_exact(H) - TWO_DISKS, 0.5, 1.3)
