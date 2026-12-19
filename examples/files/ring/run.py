"""One eigen solve, every energy of the ring, held to LAPACK.

    python examples/files/ring/run.py          # a few seconds; writes ring.png
"""
import pathlib
import sys

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent


def setup():
    return sel.Program((here / "ring.sel").read_text())


def solve(p):
    return p.run("ground")


def check(w):
    vals, vecs = reference.levels()
    assert w.converged, w
    assert np.allclose(w.spectrum, vals, atol=1e-12)        # all sixteen
    v = np.asarray(w["v"])
    assert abs(abs(v @ vecs[:, 0]) - 1) < 1e-12             # the state, up to sign
    assert abs(float(w.objective) - vals[0]) < 1e-12
    return vals, v * np.sign(v.sum())


def draw(vals, v):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plt.style.context("dark_background"):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.4, 5.2), dpi=150)
        th = 2 * np.pi * np.arange(reference.N) / reference.N
        x, y = np.cos(th), np.sin(th)
        for i in range(reference.N):
            j = (i + 1) % reference.N
            ax.plot([x[i], x[j]], [y[i], y[j]], color="#777777", lw=1.0 if j == 0 else 2.2,
                    ls=":" if j == 0 else "-", zorder=1)
        top = np.abs(v).max()
        m = ax.scatter(x, y, s=1500 * (np.abs(v) / top) + 30, c=v, cmap="coolwarm",
                       vmin=-top, vmax=top, edgecolors="white", linewidths=0.8, zorder=2)
        for i in range(reference.N):
            ax.text(1.27 * x[i], 1.27 * y[i], str(i), ha="center", va="center", fontsize=9)
        fig.colorbar(m, ax=ax, shrink=0.75, label="amplitude")
        ax.set_aspect("equal"), ax.axis("off"), ax.set_xlim(-1.45, 1.45), ax.set_ylim(-1.45, 1.45)
        ax.set_title("The state of least energy (site 15 to 0 is the weak link)", fontsize=10)

        k = np.arange(reference.N)
        neg = vals < 0
        bx.axhline(0, color="white", lw=0.8)
        bx.vlines(k, 0, vals, color="#444444", lw=1)
        bx.plot(k[~neg], vals[~neg], "o", color="#4da3ff", ms=8, label="positive")
        bx.plot(k[neg], vals[neg], "v", color="#ff8a3d", ms=9, label="negative")
        bx.plot(k, np.linalg.eigvalsh(reference.matrix()), "+", color="white", ms=5, label="LAPACK")
        bx.set_xlabel("level"), bx.set_ylabel("energy")
        bx.legend(frameon=False, loc="lower right")
        bx.set_title("Every level, from the one solve", fontsize=10)
        fig.tight_layout()
        fig.savefig(here / "ring.png")
    print(f"wrote {here / 'ring.png'}")


def main():
    w = solve(setup())
    vals, v = check(w)
    print(w)
    print(f"levels {vals[0]:.4f} to {vals[-1]:.4f}, {int((vals < 0).sum())} negative; "
          f"largest difference from LAPACK {np.abs(w.spectrum - vals).max():.1e}")
    if "--no-plot" not in sys.argv:
        draw(vals, v)


if __name__ == "__main__":
    main()
