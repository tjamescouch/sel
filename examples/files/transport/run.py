"""Solve entropic optimal transport between two glyphs by its dual, check
the plan against an independent log-domain Sinkhorn solve (reference.py),
and draw the displacement interpolation: the language's argmin "@" carried
into its lambda.

    python examples/files/transport/run.py        # about half a minute; writes transport.png
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
N, M, EPS = 2200, 1800, 0.01


# ---------------------------------------------------------------- setup

def glyph_points(ch, n, seed):
    """n points sampled uniformly from the interior of a glyph."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.path import Path as MPath
    from matplotlib.textpath import TextPath

    tp = TextPath((0, 0), ch, size=100, prop=FontProperties(family="DejaVu Sans"))
    comp = MPath.make_compound_path(*[MPath(p) for p in tp.to_polygons()])
    ext = tp.get_extents()
    rng = np.random.default_rng(seed)
    pts = np.empty((0, 2))
    while len(pts) < n:
        cand = rng.uniform([ext.x0, ext.y0], [ext.x1, ext.y1], size=(4 * n, 2))
        pts = np.vstack([pts, cand[comp.contains_points(cand)]])
    pts = pts[:n] - pts[:n].mean(0)
    return pts / np.abs(pts).max()


def setup():
    X = glyph_points("@", N, seed=1)
    Y = glyph_points("\N{GREEK SMALL LETTER LAMDA}", M, seed=2)
    return dict(X=X, Y=Y, a=np.ones(N) / N, b=np.ones(M) / M,
                eps=EPS, n=float(N), m=float(M))


# ---------------------------------------------------------------- solve

def solve(data):
    t0 = time.time()
    p = sel.load(here / "transport.sel", data=data)
    w = p.run("plan")
    print(w)
    print(f"[solved in {time.time() - t0:.1f} s: {N + M} duals, "
          f"{N * M:,} kernel entries]")
    return p, w


# ---------------------------------------------------------------- check

def check(p, data):
    X, Y, a, b = data["X"], data["Y"], data["a"], data["b"]
    P = np.asarray(p.eval("P"))

    # the dual's gradient is the marginal mismatch, so a converged witness is
    # already the feasibility check -- assert it anyway, independently of JAX
    print(f"marginals: |P1 - a| {np.abs(P.sum(1) - a).max():.2e}, "
          f"|P'1 - b| {np.abs(P.sum(0) - b).max():.2e}")
    assert np.abs(P.sum(1) - a).max() < 1e-6
    assert np.abs(P.sum(0) - b).max() < 1e-6

    t0 = time.time()
    P_ref, C, it = reference.sinkhorn(X, Y, a, b, EPS)
    print(f"sinkhorn reference: {it} iterations, {time.time() - t0:.1f} s")

    cost_sel, cost_ref = float(p.eval("ot")), float((P_ref * C).sum())
    print(f"plan: max |P - P_ref| {np.abs(P - P_ref).max():.2e} "
          f"(entries up to {P.max():.2e})")
    print(f"transport cost: SEL {cost_sel:.9f}, Sinkhorn {cost_ref:.9f}")
    assert np.abs(P - P_ref).max() < 1e-4 * P.max()   # ~1e-6 dual error / eps
    assert abs(cost_sel - cost_ref) < 1e-7
    return P


# ----------------------------------------------------------------- draw

def draw(P, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    X, Y = data["X"], data["Y"]
    # displacement interpolation: each source point moves to its barycentric
    # image T[i] = sum_j P[i, j] Y[j] / a[i] along a straight line
    T = (P @ Y) / P.sum(1)[:, None]
    ang = np.arctan2(X[:, 1], X[:, 0])
    # twilight, lifted so that its dark half shows on black
    shade = 0.35 + 0.65 * plt.get_cmap("twilight")((ang + np.pi) / (2 * np.pi))
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.8), dpi=160)
    for ax, t in zip(axes, [0.0, 0.25, 0.5, 0.75, 1.0]):
        Z = (1 - t) * X + t * T
        ax.scatter(Z[:, 0], Z[:, 1], c=shade, s=2.2, lw=0)
        if t == 1.0:
            ax.scatter(Y[:, 0], Y[:, 1], c="0.35", s=1.2, lw=0, zorder=0)
        ax.set_xlim(-1.25, 1.25), ax.set_ylim(-1.25, 1.25)
        ax.set_aspect("equal"), ax.set_axis_off()
        ax.set_title(f"t = {t:g}", fontsize=11, color="0.65")
    fig.suptitle('optimal transport: the plan that carries "@" into "λ", '
                 "each point on its own straight line", y=0.99)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.02, wspace=0.04)
    fig.savefig(here / "transport.png")
    print(f"wrote {here / 'transport.png'}")


if __name__ == "__main__":
    data = setup()
    p, w = solve(data)
    P = check(p, data)
    if "--no-plot" not in sys.argv:
        draw(P, data)
