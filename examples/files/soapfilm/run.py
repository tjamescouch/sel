"""Solve the soap film and the pringle (same least-area principle, a
four-edge sculpted wire), check each against an independent
finite-difference minimisation of the same area (reference.py), and
draw them.

    python examples/files/soapfilm/run.py          # about 25 s
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
N = 48


# ---------------------------------------------------------------- solve

def solve():
    t0 = time.time()
    p = sel.load(here / "soapfilm.sel")
    w = p.run("area")
    print(w)
    print(f"[solved in {time.time() - t0:.1f} s]")
    return w


# ---------------------------------------------------------------- check

def check(w):
    # sample the film on a grid
    xs = np.linspace(0, 1, N + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    g = reference.boundary(X, Y)
    U = g + X * (1 - X) * Y * (1 - Y) * np.asarray(w.fn("v", grid=True)(X, Y))

    U_fd, area_fd = reference.fd_minimal_surface(g, N)
    print(f"area: SEL {w.objective:.6f}, finite differences {area_fd:.6f} "
          f"(each carries its own discretisation error)")
    print(f"max pointwise gap between the two solutions: {np.max(np.abs(U - U_fd)):.1e}")
    assert abs(w.objective - area_fd) < 2e-3
    assert np.max(np.abs(U - U_fd)) < 2e-2
    return X, Y, U


# ----------------------------------------------------------------- draw

def draw(X, Y, U):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7.5, 5.6), dpi=160)
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, U, cmap="viridis", rstride=1, cstride=1,
                    linewidth=0, antialiased=True)
    ax.set_title("The soap film: argmin over v of the area functional")
    ax.set_xlabel("x"), ax.set_ylabel("y")
    ax.view_init(elev=28, azim=-60)
    fig.tight_layout()
    fig.savefig(here / "soapfilm.png")
    print(f"wrote {here / 'soapfilm.png'}")


def pringle():
    t0 = time.time()
    p = sel.load(here / "pringle.sel")
    w = p.run("tent")
    print(w)
    print(f"[pringle solved in {time.time() - t0:.1f} s]")

    xs = np.linspace(0, 1, N + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    g = reference.pringle_boundary(X, Y)
    U = g + X * (1 - X) * Y * (1 - Y) * np.asarray(w.fn("v", grid=True)(X, Y))
    U_fd, area_fd = reference.fd_minimal_surface(g, N)
    print(f"pringle area: SEL {w.objective:.6f}, finite differences {area_fd:.6f}")
    print(f"max pointwise gap: {np.max(np.abs(U - U_fd)):.1e}")
    assert abs(w.objective - area_fd) < 4e-3
    assert np.max(np.abs(U - U_fd)) < 2e-2
    return X, Y, U


def draw_pringle(X, Y, U):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(7.5, 5.6), dpi=160)
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, U, cmap="magma", rstride=1, cstride=1,
                    linewidth=0, antialiased=True)
    ax.set_title("The pringle: the same argmin, a four-edge sculpted wire")
    ax.set_xlabel("x"), ax.set_ylabel("y")
    ax.view_init(elev=30, azim=-55)
    fig.tight_layout()
    fig.savefig(here / "pringle.png")
    print(f"wrote {here / 'pringle.png'}")


if __name__ == "__main__":
    w = solve()
    X, Y, U = check(w)
    if "--no-plot" not in sys.argv:
        draw(X, Y, U)
    Xp, Yp, Up = pringle()
    if "--no-plot" not in sys.argv:
        draw_pringle(Xp, Yp, Up)
