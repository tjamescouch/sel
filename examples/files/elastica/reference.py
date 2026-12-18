"""Independent checks for the elastica, kept apart from the solve.

On the buckled branch the angle is odd about the midpoint, so the
constraint's multiplier vanishes and the Euler-Lagrange equation is the
pendulum equation th'' = -lam * sin(th) with free ends th'(0) = th'(1) = 0.
That gives two independent references:

- the exact pitchfork: a half period of the pendulum fits the rod, so
  sqrt(lam) = 2 K(sin(th_max / 2)) with K the complete elliptic integral
  (th_max -> 0 recovers Euler's critical load lam_c = pi^2);
- the profile, in closed form: the pendulum equation with th'(0) = 0 and
  th(0) = th_max is solved exactly by Jacobi elliptic functions,
  th(s) = 2 arcsin(k cd(sqrt(lam) s, k)) with k = sin(th_max / 2).
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import ellipj, ellipk

LAM_C = np.pi ** 2


def theta_max_exact(lam):
    """The buckled amplitude at load lam > lam_c: sqrt(lam) = 2 K(sin(a/2))."""
    if lam <= LAM_C:
        return 0.0
    f = lambda a: 2.0 * ellipk(np.sin(a / 2.0) ** 2) - np.sqrt(lam)
    return brentq(f, 1e-9, np.pi - 1e-9)


def buckled_exact(lam, ss):
    """The buckled profile in closed form: th(s) = 2 arcsin(k cd(sqrt(lam)
    s, k)), k = sin(th_max / 2), cd = cn / dn. cd(0) = 1 gives th(0) =
    th_max; the half period 2K(k)/sqrt(lam) = 1 puts th'(1) = 0 and
    th(1) = -th_max."""
    k = np.sin(theta_max_exact(lam) / 2.0)
    _, cn, dn, _ = ellipj(np.sqrt(lam) * np.asarray(ss), k ** 2)
    return 2.0 * np.arcsin(k * cn / dn)


def energy(ss, ths, lam):
    """The elastica energy of a sampled profile, by trapezoid."""
    thp = np.gradient(ths, ss)
    return float(np.trapezoid(0.5 * thp ** 2 + lam * np.cos(ths), ss))


def rod_shape(ss, ths):
    """(x, y) of the rod's centreline from its angle."""
    xs = np.concatenate([[0.0], np.cumsum(
        0.5 * (np.cos(ths[:-1]) + np.cos(ths[1:])) * np.diff(ss))])
    ys = np.concatenate([[0.0], np.cumsum(
        0.5 * (np.sin(ths[:-1]) + np.sin(ths[1:])) * np.diff(ss))])
    return xs, ys
