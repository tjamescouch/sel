"""Shortest paths three ways: a Bellman recurrence, one argmax, and the
classic algorithms (Dijkstra, A*) as the independent references.

    python examples/files/paths/run.py           # writes paths.png
    python examples/files/paths/run.py --no-plot
"""
import pathlib
import sys

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
N, SEED = 32, 7


def setup(n=N, seed=SEED):
    c = reference.make_cost(n, seed)
    start, goal = (1, 1), (n - 3, n - 3)
    V0 = np.full((n, n), 1e9)
    V0[goal] = 0.0
    M = np.ones((n, n)); M[goal] = 0.0
    data = dict(c=c, V0=V0, M=M, n=n, K=3 * n, gi=goal[0], gj=goal[1])
    return data, c, start, goal


def solve(data):
    prog = sel.Program((here / "paths.sel").read_text(), data=data)
    bell = np.asarray(prog.eval("bell"))
    w = prog.run("field")
    print(w)
    return prog, bell, w


def check(data, prog, bell, w, c, start, goal):
    K = data["K"]
    gap = {}
    # the recurrence reached its fixed point and stayed
    gap["fixed point"] = float(np.max(np.abs(
        np.asarray(prog.eval(f"V[{K}]")) - np.asarray(prog.eval(f"V[{K - 1}]")))))
    # route 1 vs the algorithm
    D = reference.dijkstra(c, goal)
    gap["bellman vs dijkstra"] = float(np.max(np.abs(bell - D)))
    # route 2 (the argmax) vs route 1, and vs scipy's LP solver; the dual
    # field is a potential, defined up to a constant: read it from the goal
    u = np.asarray(w["u"]); u = u - u[goal]
    gap["argmax vs bellman"] = float(np.max(np.abs(u - bell)))
    gap["LP (scipy) vs bellman"] = float(np.max(np.abs(reference.lp(c, goal) - bell)))
    # A* agrees with Dijkstra and with the field, and expands fewer cells
    a_cost, a_done = reference.astar(c, start, goal)
    d_cost, d_done = reference.dijkstra_visits(c, start, goal)
    a_vis, d_vis = int(a_done.sum()), int(d_done.sum())
    gap["A* vs dijkstra"] = abs(a_cost - d_cost)
    gap["A* vs the field"] = abs(a_cost - bell[start])
    for k, g in gap.items():
        print(f"{k:<24}{g:.1e}")
        assert g < (1e-4 if "argmax" in k else 1e-6 if "LP" in k else 1e-9), (k, g)
    assert w.converged
    assert a_vis < d_vis, (a_vis, d_vis)
    # the greedy walk down the field is an optimal path: it pays exactly V[start]
    path = reference.backtrack(bell, start)
    paid = c[tuple(path[:-1].T)].sum()
    assert abs(paid - bell[start]) < 1e-9
    print(f"A* expands {a_vis} cells to Dijkstra's {d_vis}; "
          f"the path pays {paid:.3f} = V[start]")
    return path, (a_done, d_done)


def draw(c, bell, w, start, goal, path, visits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a_done, d_done = visits
    fig, ax = plt.subplots(1, 3, figsize=(13.2, 4.6), dpi=160, layout="constrained")
    fig.suptitle('shortest paths as one selection:  "field = @+[u] '
                 'mean(u - u[gi, gj]) st u - up(u) <= c, ..."', fontsize=12)

    ax[0].imshow(c, cmap="magma_r", vmax=4.0)
    ax[0].set_title("the terrain: lumps and two walls\n(walls cost 60, not infinity)")

    u = np.asarray(w["u"]); u = u - u[goal]
    im = ax[1].imshow(u, cmap="viridis")
    ax[1].contour(u, levels=14, colors="w", linewidths=0.6, alpha=0.8)
    ax[1].set_title("cost-to-goal, from the argmax\n(equals Bellman and Dijkstra)")
    fig.colorbar(im, ax=ax[1], shrink=0.8)

    # the cells each point-to-point search actually settled
    ax[2].imshow(c, cmap="gray_r", vmax=4.0, alpha=0.3)
    both = np.where(a_done, 1.5, np.where(d_done, 0.55, np.nan))
    ax[2].imshow(both, cmap="Blues", vmin=0, vmax=2, alpha=0.65)
    ax[2].set_title(f"cells each search settles, same path\n"
                    f"A* {int(a_done.sum())} (dark) inside Dijkstra's {int(d_done.sum())} (light)")

    for a in ax:
        a.plot(path[:, 1], path[:, 0], "-", color="crimson", lw=2.2)
        a.plot(*start[::-1], "o", color="crimson", ms=7)
        a.plot(*goal[::-1], "*", color="gold", ms=14, mec="k")
        a.set_xticks([]); a.set_yticks([])
    fig.savefig(here / "paths.png")
    print("wrote paths.png")


if __name__ == "__main__":
    data, c, start, goal = setup()
    prog, bell, w = solve(data)
    path, visits = check(data, prog, bell, w, c, start, goal)
    if "--no-plot" not in sys.argv:
        draw(c, bell, w, start, goal, path, visits)
