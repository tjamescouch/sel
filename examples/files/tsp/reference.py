"""Independent references for tsp.sel: brute force on instances small enough
to enumerate, and nearest-neighbour + 2-opt local search for the rest."""
import itertools

import numpy as np


def make_cities(n, seed):
    return np.random.default_rng(seed).random((n, 2))


def tour_length(C, order):
    n = len(C)
    return float(sum(np.linalg.norm(C[order[i]] - C[order[(i + 1) % n]])
                     for i in range(n)))


def exact(C):
    """The optimal tour by enumeration (fix city 0; n <= 10 or so)."""
    n = len(C)
    best, arg = np.inf, None
    for p in itertools.permutations(range(1, n)):
        o = (0,) + p
        L = tour_length(C, o)
        if L < best:
            best, arg = L, np.array(o)
    return best, arg


def two_opt(C, restarts=20, seed=0):
    """Nearest-neighbour starts polished by 2-opt until no move helps;
    the best tour over the restarts."""
    n = len(C)
    rng = np.random.default_rng(seed)
    best, arg = np.inf, None
    for _ in range(restarts):
        o = [int(rng.integers(n))]
        left = set(range(n)) - set(o)
        while left:
            o.append(min(left, key=lambda j: np.linalg.norm(C[o[-1]] - C[j])))
            left.discard(o[-1])
        o = np.array(o)
        improved = True
        while improved:
            improved = False
            for i in range(n - 1):
                for j in range(i + 2, n):
                    if i == 0 and j == n - 1:
                        continue
                    a, b, c, d = o[i], o[i + 1], o[j], o[(j + 1) % n]
                    if (np.linalg.norm(C[a] - C[c]) + np.linalg.norm(C[b] - C[d])
                            < np.linalg.norm(C[a] - C[b])
                            + np.linalg.norm(C[c] - C[d]) - 1e-12):
                        o[i + 1:j + 1] = o[i + 1:j + 1][::-1]
                        improved = True
        L = tour_length(C, o)
        if L < best:
            best, arg = L, o.copy()
    return best, arg


def read_tour(C, y):
    """Each city claims its nearest ring point; the ring's order is the tour.
    Returns (order, number of distinct ring points claimed) -- a tour is only
    valid when every city gets its own point."""
    near = np.argmin(((C[:, None, :] - y[None]) ** 2).sum(-1), axis=1)
    return np.argsort(near, kind="stable"), len(set(near.tolist()))
