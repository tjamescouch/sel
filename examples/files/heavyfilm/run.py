"""Hang the film at rising loads, each solve started from the last; check it
against a closed-form catenary and a triangulated film (reference.py); and
check that past the limit the witness refuses.

    python examples/files/heavyfilm/run.py          # about 40 s; writes heavyfilm.png
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
SRC = (here / "heavyfilm.sel").read_text()
LOADS = [0.02, 0.5, 1.0, 1.5, 1.8, 1.9, 1.96, 1.99]
TOO_HEAVY = 2.0
WALLS = [0.5, 1.0, 1.3]
SAG_PER_LOAD = 0.0736713                 # -laplace(u) = 1 on the unit square


def film(load, start=None, g="0"):
    p = sel.Program(SRC).edit(k=f"k = {load!r}", g=f"g(x, y) = {g}")
    return p.run("film", start=start)


def heights(w, n, g=0.0):
    xs = np.linspace(0, 1, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    return X, Y, g + X * (1 - X) * Y * (1 - Y) * np.asarray(w.fn("v", grid=True)(X, Y))


def sag(w):
    return -float(w.fn("v")(0.5, 0.5)) / 16


# ---------------------------------------------------------------- solve

def solve():
    t0, rows, start = time.time(), [], None
    for k in LOADS:
        w = film(k, start)
        start = {"v": np.asarray(w["v"].coefficients)}
        rows.append((k, sag(w), w))
        print(f"k={k:.2f}: energy {w.objective:.6f}, centre sag {rows[-1][1]:.4f}, "
              f"certified {w.certified}")
    broken = film(TOO_HEAVY, start)
    print(f"k={TOO_HEAVY:.2f}: converged {broken.converged}")
    print(f"[{time.time() - t0:.1f} s for the sweep]")
    return rows, broken


def between_walls(k):
    """Hold two opposite edges level and the other two on the catenary that
    hangs between walls: the film must be that catenary all the way along.
    Returns the worst height error and the energy error."""
    c = reference.strip_c(k)
    g = f"(({c!r} cosh({k!r} (x - 0.5) / {c!r}) - 1) / {k!r}) (1 - 4 y (1 - y))"
    w = film(k, g=g)
    assert w.certified, w.note
    xs = np.linspace(0, 1, 33)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    exact = reference.strip(X, k)
    _, _, U = heights(w, 32, exact * (1 - 4 * Y * (1 - Y)))
    return np.max(np.abs(U - exact)), abs(w.objective - reference.strip_energy(k))


# ---------------------------------------------------------------- check

def extrapolate(coarse, fine):
    """The mesh error is O(h^2): remove it from n and 2n."""
    return fine + (fine - coarse) / 3


def check(rows, broken):
    for k in WALLS:
        du, de = between_walls(k)
        print(f"between walls, k={k}: catenary to {du:.1e}, energy to {de:.1e}")
        assert du < 1e-10 and de < 1e-12

    k, s, _ = rows[0]                    # a light film obeys the linear law
    assert abs(s / (SAG_PER_LOAD * k) - 1) < 1e-3

    worst_k = worst_u = 0.0
    for k, s, w in rows:
        assert w.certified, (k, w.note)
        (U1, k1, *_), (U2, k2, *_) = (reference.square_film(s, n) for n in (12, 24))
        worst_k = max(worst_k, abs(extrapolate(k1, k2) - k))
        gap = np.abs(extrapolate(U1, U2[::2, ::2]) - heights(w, 12)[2])
        worst_u = max(worst_u, np.max(gap))
    print(f"square frame: at the same sag the triangulated film carries the "
          f"same load to {worst_k:.1e} and has the same shape to {worst_u:.1e}")
    assert worst_k < 2e-4 and worst_u < 2e-4

    limit = extrapolate(reference.square_limit(12)[0], reference.square_limit(24)[0])
    print(f"largest load on the square: {limit:.4f}; between walls: "
          f"{reference.strip_limit()[0]:.4f}")
    soft = [reference.softest(*reference.square_film(s, 12)[:2])
            for s in (0.1, 0.28, 0.34, 0.45)]
    print("stiffness of the softest mode at sags .10 .28 .34 .45: "
          + " ".join(f"{e:+.1e}" for e in soft))
    assert soft[0] > soft[1] > 0 > soft[2] > soft[3]
    assert abs(limit - 1.992) < 1e-3 and LOADS[-1] < limit < TOO_HEAVY
    assert broken.converged is False and not broken.certified
    assert broken.objective < 0 < 0.9 < min(w.objective for *_, w in rows)
    return limit


# ----------------------------------------------------------------- draw

def draw(rows, limit):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11.5, 4.9), dpi=150)
    ax = fig.add_axes([0.0, 0.02, 0.5, 0.86], projection="3d")
    k, s, w = rows[-1]
    X, Y, U = heights(w, 48)
    ax.plot_surface(X, Y, U, cmap="viridis", rstride=1, cstride=1, linewidth=0)
    ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], 0, color="black", lw=2)
    ax.set_box_aspect((1, 1, 0.45))
    ax.view_init(elev=14, azim=-58)
    ax.set_zticks([0, -0.1, -0.2])
    ax.set_title(f"k = {k}, just under the limit: it sags {s:.2f} of the frame",
                 fontsize=10)

    ax = fig.add_axes([0.59, 0.13, 0.38, 0.72])
    sags = np.linspace(0.01, 0.46, 24)
    loads = reference.square_load_curve(sags, 24)
    top = int(np.argmax(loads))
    ax.plot(loads[:top + 1], sags[:top + 1], color="#4878a8",
            label="triangulated film, hanging")
    ax.plot(loads[top:], sags[top:], "--", color="#4878a8",
            label="balanced, but not a minimum")
    ax.plot([r[0] for r in rows], [r[1] for r in rows], "o", color="#d1495b",
            label="SEL, certified", zorder=3)
    ax.plot([0, 2], [0, 2 * SAG_PER_LOAD], ":", color="gray",
            label="light-film law, sag = 0.0737 k")
    ax.axvline(limit, color="black", lw=0.8)
    ax.text(limit + 0.02, 0.02, "no film", fontsize=9)
    ax.set_xlim(0, 2.35), ax.set_ylim(0, 0.47)
    ax.set_xlabel("load k"), ax.set_ylabel("sag at the centre / frame side")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle(f"A soap film carries its own weight up to k = {limit:.3f}; "
                 "SEL certifies 1.99 and refuses 2.00", fontsize=12)
    fig.savefig(here / "heavyfilm.png")
    print(f"wrote {here / 'heavyfilm.png'}")


if __name__ == "__main__":
    rows, broken = solve()
    limit = check(rows, broken)
    if "--no-plot" not in sys.argv:
        draw(rows, limit)
