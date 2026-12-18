"""Solve the frustrated Allen-Cahn bridge and its quarter-turn twin, check
the degenerate pair, the wall profile against 1D theory, and the saddle
refusal on the bare double well; draw the two bridges and the wall.

    python examples/files/allencahn/run.py        # about 30 s; writes allencahn.png
"""
import pathlib
import sys
import time

import numpy as np

import sel

here = pathlib.Path(__file__).parent
SRC = (here / "allencahn.sel").read_text()
EPS = 0.14
G = np.linspace(-1.0, 1.0, 161)


def field(w, name="u"):
    GX, GY = np.meshgrid(G, G)
    return np.asarray(w.fn(name, grid=True)(GX, GY))


# ---------------------------------------------------------------- solve

def solve():
    t0 = time.time()
    w = sel.Program(SRC).run("ac")
    assert w.converged
    # the quarter-turn twin, by the equivalent program: flipping the
    # frustration to y^2 - x^2 conjugates the whole problem under
    # u -> -u, so the solves must agree exactly
    wm = sel.Program(SRC.replace("(x^2 - y^2)", "(y^2 - x^2)")).run("ac")
    assert wm.converged
    # the bare double well: the cold start is a saddle and must be refused
    cold = sel.Program(SRC.replace(" seeds 3", "")).run("well")
    seeded = sel.Program(SRC).run("well")
    print(f"bridge E={float(w.objective):.6f}, twin E={float(wm.objective):.6f}")
    print(f"well cold: E={float(cold.objective):.4f} conv={cold.converged}")
    print(f"well seeded: E={float(seeded.objective):.2e} conv={seeded.converged}")
    print(f"[{time.time() - t0:.1f} s]")
    return w, wm, cold, seeded


def wall_cut(w):
    """The two bridges are exactly degenerate, and rounding decides which
    one a cold start reaches -- so the wall is on the y-cut for one and
    the x-cut for the other (review F68). Return the cut that actually
    crosses zero in the window, with its axis label."""
    s = np.linspace(-1.0, 1.0, 2001)
    u = w.fn("u", grid=True)
    for vals, label in ((np.asarray(u(np.zeros_like(s), s)), "$u(0, y)$"),
                        (np.asarray(u(s, np.zeros_like(s))), "$u(x, 0)$")):
        i = np.where((s > 0.5) & (s < 0.95))[0]
        if np.min(vals[i]) < 0.0 < np.max(vals[i]):
            return s, vals, i, label
    raise AssertionError("neither axis cut crosses zero: no wall found")


# ---------------------------------------------------------------- check

def check(w, wm, cold, seeded):
    # the pair is exactly degenerate, and the twin is exactly -u
    assert abs(float(w.objective) - float(wm.objective)) < 1e-12
    U, Um = field(w), field(wm)
    assert float(np.max(np.abs(Um + U))) < 1e-9
    # the solved bridge is certified, not just found
    assert "positive definite" in (w.note or "")
    # the wall's slope matches the 1D profile tanh(d / (sqrt(2) eps)):
    # slope 1 / (sqrt(2) eps) at the crossing, within 10 percent
    ys, cut, i, _ = wall_cut(w)
    j = i[np.argmin(np.abs(cut[i]))]
    slope = abs((cut[j + 1] - cut[j - 1]) / (ys[j + 1] - ys[j - 1]))
    theory = 1.0 / (np.sqrt(2.0) * EPS)
    print(f"wall slope {slope:.3f} vs 1D theory {theory:.3f} "
          f"({100 * abs(slope / theory - 1):.1f} percent off)")
    assert abs(slope / theory - 1.0) < 0.10
    # the bare well: u = 0 is refused as a saddle, by name
    assert not cold.converged
    assert abs(float(cold.objective) - 1.0) < 1e-6   # 0.25 * 1 * area 4
    assert "saddle" in (cold.note or "")
    # and seeds drop into a pure phase
    assert seeded.converged
    assert float(seeded.objective) < 1e-8
    Us = field(seeded)
    assert float(np.max(np.abs(np.abs(Us) - 1.0))) < 1e-4
    print("all checks passed")


# ---------------------------------------------------------------- draw

def draw(w, wm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    U, Um = field(w), field(wm)
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(12.6, 4.2))
    for ax, Z, title in ((ax1, U, "the bridge (cold start)"),
                         (ax2, Um, "its twin ($y^2 - x^2$): exactly $-u$")):
        im = ax.imshow(Z, extent=[-1, 1, -1, 1], origin="lower",
                       cmap="RdBu_r", vmin=-1.05, vmax=1.05)
        ax.contour(G, G, Z, levels=[0.0], colors="k", linewidths=1.0)
        ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax2, fraction=0.046)

    ys, cut, i, cut_label = wall_cut(w)
    j = i[np.argmin(np.abs(cut[i]))]
    y0 = ys[j]
    ax3.plot(ys, cut, lw=2, label=cut_label)
    win = np.abs(ys - y0) < 0.3
    sgn = np.sign(cut[j - 1] - cut[j + 1])      # the twin's wall is mirrored
    ax3.plot(ys[win], np.tanh(sgn * (y0 - ys[win]) / (np.sqrt(2) * EPS)), "--",
             color="tab:red", lw=1.6,
             label="1D theory: $\\tanh\\frac{d}{\\sqrt{2}\\,\\varepsilon}$")
    ax3.set_title("the wall, against the 1D profile", fontsize=10)
    ax3.set_xlabel("position along the cut")
    ax3.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(here / "allencahn.png", dpi=150)
    print(f"wrote {here / 'allencahn.png'}")


if __name__ == "__main__":
    w, wm, cold, seeded = solve()
    check(w, wm, cold, seeded)
    if "--no-plot" not in sys.argv:
        draw(w, wm)
