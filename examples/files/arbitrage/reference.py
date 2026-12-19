"""Independent answers for the arbitrage example. No SEL: the same problem as
a textbook linear program (scipy's HiGHS), and the definition itself, every
round trip multiplied out in exact fractions."""
import itertools
from fractions import Fraction

import numpy as np
import scipy.optimize as so

NAMES = ["USD", "EUR", "GBP", "JPY"]
WORTH = np.array([1, 1.10, 1.27, 0.0067])
COST = 1e-4 * np.array([[0, 2, 3, 4], [2, 0, 5, 6], [3, 5, 0, 7], [4, 6, 7, 0]])


def quotes(edge):
    """Consistent quotes with costs, then the EUR/GBP pair marked up by `edge`
    on both sides, so that pair alone never offers a round trip."""
    q = np.outer(WORTH, 1 / WORTH) * (1 - COST)
    q[1, 2] *= 1 + edge
    q[2, 1] /= 1 + edge
    return np.array([[float(f"{v:.6g}") for v in row] for row in q])


def best_profit(q):
    """The trade as a linear program: dollars, at most one per pair."""
    n = len(q)
    g = q * WORTH / WORTH[:, None]
    np.fill_diagonal(g, 0.0)
    short = np.zeros((n, n * n))               # what leaves j minus what arrives
    for i, j in itertools.product(range(n), repeat=2):
        short[j, n * i + j] -= g[i, j]
        short[j, n * j + i] += 1
    r = so.linprog(-(g - 1).ravel(), A_ub=short, b_ub=np.zeros(n), bounds=(0, 1),
                   options={"primal_feasibility_tolerance": 1e-10,
                            "dual_feasibility_tolerance": 1e-10})
    assert r.status == 0, r.message
    return -r.fun


def best_loop(q):
    """(what one unit becomes, the round trip) over every simple cycle."""
    exact = [[Fraction(repr(float(v))) for v in row] for row in q]
    best = (Fraction(0), ())
    for k in range(2, len(q) + 1):
        for loop in itertools.permutations(range(len(q)), k):
            if loop[0] != min(loop):
                continue
            out = Fraction(1)
            for a, b in zip(loop, loop[1:] + loop[:1]):
                out *= exact[a][b]
            best = max(best, (out, loop))
    return best


# --------------------------------------------- the part that suits hardware

def ticks(q):
    """Quotes as the integers a feed would carry: units of 1e-10."""
    return [[round(Fraction(repr(float(v))) * 10 ** 10) for v in row] for row in q]


def alarms(quote_ticks, price):
    """The quotes that beat the fair prices. Integers only: one multiply and
    one compare per quote, nothing rounded."""
    n = len(price)
    return [(i, j) for i in range(n) for j in range(n)
            if i != j and quote_ticks[i][j] * price[j] > price[i] * 10 ** 10]
