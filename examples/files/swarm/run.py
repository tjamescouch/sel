"""Solve the swarm crossing -- 24 agents, 15,732 pairwise separation
constraints -- check a small instance of the same program against scipy's
SLSQP (reference.py), and draw the vortex the separation constraint makes.

    python examples/files/swarm/run.py            # about 20 s; writes swarm.png
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
N, T = 24, 56


# ---------------------------------------------------------------- solve

def solve():
    data, line, dmin, ang, ts = reference.instance(N, T, 0.98 * np.pi, 0.9)
    p = sel.Program((here / "swarm.sel").read_text(), data=data)
    t0 = time.time()
    w = p.run("traj", start={"p": line})
    print(w)
    npairs = (T + 1) * N * (N - 1) // 2
    print(f"[{time.time() - t0:.1f} s: {(T + 1) * N * 2} unknowns, "
          f"{npairs:,} pairwise constraints "
          f"(handed to the solver as {(T + 1) * N * N:,} rows) "
          f"+ {2 * N * 2} endpoint equalities]")
    return w, data, line, dmin, ang, ts


# ---------------------------------------------------------------- check

def check(w, data, line, dmin):
    path = np.asarray(w["p"])
    dmins = reference.pairwise_min(path)
    print(f"closest pair ever: {dmins.min():.9f} (dmin {dmin:.9f}); "
          f"straight lines would reach {reference.pairwise_min(line).min():.3f}")
    # the solver may stop with the gradient small, or stalled with the
    # constraints met (seen on slow machines) -- so assert on the evidence,
    # not on the stop reason
    assert w.violation < 1e-6
    assert w.converged or w.grad_norm < 1e-4 * (1 + abs(w.objective))
    assert dmins.min() > dmin - 1e-6
    assert np.abs(path[0] - data["P0"]).max() < 1e-8
    assert np.abs(path[-1] - data["P1"]).max() < 1e-8

    # independent check: scipy SLSQP on a small instance of the same program
    sdata, sline, sdmin, _, _ = reference.instance(8, 24, 0.75 * np.pi, 0.46)
    ws = sel.Program((here / "swarm.sel").read_text(), data=sdata).run(
        "traj", start={"p": sline})
    res = reference.slsqp(sdata["P0"], sdata["P1"], sline, sdmin)
    print(f"small instance: SEL {ws.objective:.9f}, SLSQP {res.fun:.9f} "
          f"(success={res.success})")
    assert res.success
    assert abs(ws.objective - res.fun) < 1e-6 * (1 + res.fun)


# ----------------------------------------------------------------- draw

def draw(w, data, line, dmin, ang, ts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from scipy.interpolate import CubicSpline
    plt.style.use("dark_background")

    path = np.asarray(w["p"])
    dmins = reference.pairwise_min(path)
    tf = np.linspace(0, 1, 400)
    dense = CubicSpline(ts, path, axis=0)(tf)
    # twilight, lifted so that its dark half shows on black
    cmap = lambda x: 0.35 + 0.65 * np.asarray(plt.get_cmap("twilight")(x))
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 6.2), dpi=160,
                                  gridspec_kw={"width_ratios": [1.1, 1]})
    for i in range(N):
        pts = dense[:, i, :].reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        col = np.tile(np.array(cmap(ang[i] / (2 * np.pi))), (len(segs), 1))
        col[:, 3] = 0.22 + 0.78 * tf[:-1]          # fade in along the flight
        ax.add_collection(LineCollection(segs, colors=col, lw=1.9, capstyle="round"))
    ax.scatter(*data["P1"].T, s=26, c=cmap(ang / (2 * np.pi)), zorder=5)
    ax.set_xlim(-1.16, 1.16), ax.set_ylim(-1.16, 1.16)
    ax.set_aspect("equal"), ax.set_axis_off()
    ax.set_title("24 agents, ring to rotated ring; trails fade in with time",
                 fontsize=10, color="0.65")

    ax2.plot(ts, reference.pairwise_min(line), color="0.35", lw=1.4,
             label="straight lines (infeasible)")
    ax2.plot(ts, dmins, color="#4fb3f0", lw=2, label="solved swarm")
    ax2.axhline(dmin, color="0.6", ls="--", lw=1)
    ax2.text(0.012, dmin + 0.004, "dmin", fontsize=9, color="0.6")
    ax2.set_xlabel("t"), ax2.set_ylabel("closest pair distance")
    ax2.legend(frameon=False, fontsize=9, loc="center")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.set_title("the constraint, exactly active through the crossing",
                  fontsize=10, color="0.65")
    npairs = (T + 1) * N * (N - 1) // 2
    fig.suptitle("the swarm crossing: argmin energy  st  apart at every moment "
                 f"-- {npairs:,} pairwise constraints", y=0.98)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.1, wspace=0.12)
    fig.savefig(here / "swarm.png")
    print(f"wrote {here / 'swarm.png'}")


if __name__ == "__main__":
    w, data, line, dmin, ang, ts = solve()
    check(w, data, line, dmin)
    if "--no-plot" not in sys.argv:
        draw(w, data, line, dmin, ang, ts)
