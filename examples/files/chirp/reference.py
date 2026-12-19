"""The same two fits by scipy's least squares, and a plain Fourier scan for
the strongest frequency left in a residual."""
import numpy as np
import scipy.optimize as so

T = np.linspace(0, 12, 160)
Y = (np.exp(-0.18 * T) * np.cos(2.6 * T) + 0.42 * np.exp(-0.12 * T) * np.sin(5.1 * T)
     + 0.04 * np.sin(17 * T))


def mode(a, b, d, w):
    return np.exp(-d * T) * (a * np.cos(w * T) + b * np.sin(w * T))


def fit(start):
    """(parameters, residual) with one mode per four numbers of `start`."""
    r = so.least_squares(lambda p: Y - sum(mode(*q) for q in np.reshape(p, (-1, 4))), start,
                         xtol=1e-15, ftol=1e-15, gtol=1e-15)
    return r.x, r.fun


def strongest(r, lo=0.5, hi=25.0):
    w = np.linspace(lo, hi, 4901)
    return w[np.abs(np.exp(-1j * np.outer(w, T)) @ r).argmax()]
