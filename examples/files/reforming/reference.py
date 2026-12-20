"""The textbook route to the same equilibrium: write the two reactions, turn
their free energies into equilibrium constants, and find the two extents.
Only the thermodynamic coefficients are shared with the SEL program.

    CH4 + H2O = CO  + 3 H2     extent x
    CO  + H2O = CO2 +   H2     extent y
"""
import numpy as np
from scipy.optimize import brentq

SPECIES = ("CH4", "H2O", "CO", "CO2", "H2")


def potentials(low, high, T):
    """mu / RT at 1 atm from h/RT - s/R of the NASA polynomials."""
    a = np.asarray(low if T < 1000 else high).T
    h = a[0] + a[1] * T / 2 + a[2] * T**2 / 3 + a[3] * T**3 / 4 + a[4] * T**4 / 5 + a[5] / T
    s = a[0] * np.log(T) + a[1] * T + a[2] * T**2 / 2 + a[3] * T**3 / 3 + a[4] * T**4 / 4 + a[6]
    return h - s


def moles(x, y):
    return np.array([1 - x, 3 - x - y, x - y, y, 3 * x + y])


def composition(low, high, T, P):
    mu = potentials(low, high, T)
    lnK1 = -(mu[2] + 3 * mu[4] - mu[0] - mu[1])
    lnK2 = -(mu[3] + mu[4] - mu[2] - mu[1])
    tiny = 1e-13

    def shift(y, x):  # second reaction, for a given first one
        n = np.log(moles(x, y))
        return n[3] + n[4] - n[2] - n[1] - lnK2

    def best_y(x):
        return brentq(shift, x * tiny, x * (1 - tiny), args=(x,), xtol=1e-15)

    def reform(x):
        n = moles(x, best_y(x))
        ln = np.log(n)
        return (ln[2] + 3 * ln[4] - ln[0] - ln[1]
                + 2 * np.log(P / n.sum()) - lnK1)

    x = brentq(reform, 1e-6, 1 - 1e-12, xtol=1e-15)
    return moles(x, best_y(x))
