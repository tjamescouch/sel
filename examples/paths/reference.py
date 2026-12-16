"""Independent references for paths.sel: Dijkstra and A* (the algorithms),
and scipy's LP solver on the same shortest-path dual.

The problem, fixed once for every route: walk the 4-neighbour grid paying
c[i, j] for every cell you stand on except the goal; V[i, j] is the
cheapest total from (i, j) to the goal, so V[goal] = 0 and
V[a] = c[a] + min over neighbours of V."""
import heapq

import numpy as np
import scipy.optimize as so
import scipy.sparse as sp


def make_cost(n, seed=7):
    """Lumpy terrain plus two walls with gaps (dear but not forbidden)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)
    Y, X = np.meshgrid(x, x, indexing="ij")
    c = (1.0 + 1.5 * np.exp(-((X - .3) ** 2 + (Y - .7) ** 2) / .02)
         + 1.2 * np.exp(-((X - .7) ** 2 + (Y - .25) ** 2) / .03)
         + 0.3 * rng.random((n, n)))
    wall = np.zeros((n, n), bool)
    wall[n // 4, :] = True                  # full-width walls, one gap each:
    wall[n // 4, (3 * n) // 4:(3 * n) // 4 + 3] = False
    wall[(5 * n) // 8, :] = True            # the path has to thread them
    wall[(5 * n) // 8, n // 8:n // 8 + 3] = False
    return np.where(wall, 60.0, c)


def neighbours(i, j, n):
    for a, b in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
        if 0 <= a < n and 0 <= b < n:
            yield a, b


def dijkstra(c, goal):
    """The exact distance-to-goal field, expanded from the goal."""
    n = c.shape[0]
    V = np.full((n, n), np.inf)
    V[goal] = 0.0
    heap, done = [(0.0, goal)], np.zeros((n, n), bool)
    while heap:
        d, u = heapq.heappop(heap)
        if done[u]:
            continue
        done[u] = True
        for v in neighbours(*u, n):
            nd = d + c[v]                      # stepping back onto v pays c[v]
            if nd < V[v]:
                V[v] = nd
                heapq.heappush(heap, (nd, v))
    return V


def astar(c, start, goal):
    """Point-to-point A* with the admissible, consistent heuristic
    h(x) = max(L1(x, goal) - 1, 0) * min(c): same answer as Dijkstra,
    fewer cells expanded. Returns (cost, mask of cells expanded)."""
    n = c.shape[0]
    cmin = float(c.min())

    def h(u):
        return max(abs(u[0] - goal[0]) + abs(u[1] - goal[1]) - 1, 0) * cmin

    g = np.full((n, n), np.inf)
    g[start] = c[start]                        # you pay for the cell you start on
    heap, done = [(g[start] + h(start), start)], np.zeros((n, n), bool)
    while heap:
        _, u = heapq.heappop(heap)
        if done[u]:
            continue
        done[u] = True
        if u == goal:
            return g[goal] - c[goal], done              # the goal itself is free
        for v in neighbours(*u, n):
            nd = g[u] + c[v]
            if nd < g[v]:
                g[v] = nd
                heapq.heappush(heap, (nd + h(v), v))
    raise ValueError("no path")


def dijkstra_visits(c, start, goal):
    """Point-to-point Dijkstra (A* with h = 0), for the expansion count."""
    n = c.shape[0]
    g = np.full((n, n), np.inf)
    g[start] = c[start]
    heap, done = [(g[start], start)], np.zeros((n, n), bool)
    while heap:
        _, u = heapq.heappop(heap)
        if done[u]:
            continue
        done[u] = True
        if u == goal:
            return g[goal] - c[goal], done
        for v in neighbours(*u, n):
            nd = g[u] + c[v]
            if nd < g[v]:
                g[v] = nd
                heapq.heappush(heap, (nd, v))
    raise ValueError("no path")


def lp(c, goal):
    """scipy's HiGHS on the shortest-path dual that paths.sel states:
    maximise sum(u) subject to u[a] - u[b] <= c[a] on every edge, u[goal] = 0."""
    n = c.shape[0]
    idx = lambda i, j: i * n + j
    rows, cols, vals, rhs = [], [], [], []
    r = 0
    for i in range(n):
        for j in range(n):
            for a, b in neighbours(i, j, n):
                rows += [r, r]
                cols += [idx(i, j), idx(a, b)]
                vals += [1.0, -1.0]
                rhs.append(c[i, j])
                r += 1
    A = sp.csr_matrix((vals, (rows, cols)), shape=(r, n * n))
    eq = sp.csr_matrix(([1.0], ([0], [idx(*goal)])), shape=(1, n * n))
    res = so.linprog(-np.ones(n * n), A_ub=A, b_ub=np.array(rhs),
                     A_eq=eq, b_eq=[0.0], bounds=(None, None), method="highs")
    assert res.status == 0, res.message
    return res.x.reshape(n, n)


def backtrack(V, start):
    """Follow the field downhill from start to the goal."""
    n = V.shape[0]
    path, u = [start], start
    while V[u] > 0:
        u = min(neighbours(*u, n), key=lambda v: V[v])
        path.append(u)
    return np.array(path)
