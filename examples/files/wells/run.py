"""Solve the same problem from a dozen starts and see which valley each one
reaches; hold every answer to the minima a fine grid finds.

    python examples/files/wells/run.py          # a few seconds; writes wells.png
"""
import pathlib
import sys

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
STARTS = [(x, y) for x in (-2.0, -0.6, 0.6, 2.0) for y in (-2.0, 0.2, 2.0)]


def setup():
    return sel.Program((here / "wells.sel").read_text())


def solve(p, start=None):
    return p.run("well", start=start and {"x": start[0], "y": start[1]})


def check(w, found):
    """Which of the reference's valleys this certified answer is."""
    assert w.certified, w
    at = np.array([float(w["x"]), float(w["y"])])
    far = [np.hypot(*(at - v[:2])) for v in found]
    k = int(np.argmin(far))
    assert far[k] < 1e-6 and abs(float(w.objective) - found[k][2]) < 1e-10, (at, found)
    return k


def draw(w, found, trips):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.style.context("dark_background"):
        g = np.linspace(-3, 3, 181)
        X, Y = np.meshgrid(g, g, indexing="ij")
        # the solver's own objective, asked at every point of the window
        Z = w.problem.objective(np.stack([X.ravel(), Y.ravel()], 1)).reshape(X.shape)
        fig, ax = plt.subplots(figsize=(8.6, 6.8), dpi=150)
        m = ax.contourf(X, Y, Z, levels=24, cmap="magma")
        ax.contour(X, Y, Z, levels=24, colors="white", linewidths=0.35, alpha=0.6)
        s = slice(6, None, 12)
        dx, dy = np.gradient(Z, g, g)
        ax.quiver(X[s, s], Y[s, s], -dx[s, s], -dy[s, s], color="white", alpha=0.45,
                  width=0.0022, scale=55)
        shades = ["#57d3ff", "#7dff9b", "#ffd166"]
        for (a, b), k in trips:
            ax.plot([a, found[k][0]], [b, found[k][1]], "-", lw=1.1, color=shades[k])
            ax.plot(a, b, "o", ms=5, color=shades[k])
        for k, (a, b, v) in enumerate(found):
            ax.plot(a, b, "*", ms=19, color=shades[k], mec="black")
            ax.annotate(f"{v:.3f}", (a, b), (12, 10), textcoords="offset points",
                        fontsize=11, color="white", weight="bold")
        fig.colorbar(m, label="V(x, y)")
        ax.set_xlabel("x"), ax.set_ylabel("y"), ax.set_aspect("equal")
        ax.set_title("Twelve starts, twelve certified answers, three valleys", fontsize=12)
        fig.tight_layout()
        fig.savefig(here / "wells.png")
    print(f"wrote {here / 'wells.png'}")


def main():
    p, found = setup(), reference.valleys()
    w = solve(p)
    assert check(w, found) == 0
    trips = [(s, check(solve(p, s), found)) for s in STARTS]
    for k, (x, y, v) in enumerate(found):
        n = sum(t[1] == k for t in trips)
        print(f"valley at ({x:+.4f}, {y:+.4f}), depth {v:.6f}: reached from {n} of {len(trips)} starts")
    assert {t[1] for t in trips} == {0, 1, 2}
    if "--no-plot" not in sys.argv:
        draw(w, found, trips)


if __name__ == "__main__":
    main()
