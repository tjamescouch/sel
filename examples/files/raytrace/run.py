"""Recover a ball from its picture, then find out what a picture cannot say.

    python examples/files/raytrace/run.py          # a few seconds; writes raytrace.png
"""
import pathlib
import sys

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
TRUE = reference.TRUE
START = {"cx": -0.05, "cy": -0.08, "cz": 0.40, "r": 0.52, "cr": 0.28, "cg": 0.72, "cb": 0.88}


def solve(image, d, start=None):
    data = dict(zip(("dx", "dy", "dz"), d.T)) | dict(zip(("red", "green", "blue"), image.T))
    data |= dict(zip(("lx", "ly", "lz"), map(float, reference.LIGHT)))
    w = sel.Program((here / "raytrace.sel").read_text(), data=data).run("fit", start=start)
    return w, {k: float(w[k]) for k in TRUE}


def check_soft(w, got):
    """The picture has the program's own soft edge: all seven numbers come back."""
    off = max(abs(got[k] - TRUE[k]) for k in TRUE)
    assert w.converged and off < 1e-6, (w, off)
    return off


def check_hard(got, d):
    """A hard-edged picture fixes direction, apparent size and colour. It
    cannot fix distance: a ball twice as far and twice as big looks the same."""
    twin = reference.picture(reference.farther(TRUE, 2), d, "hard")
    same = np.abs(twin - reference.picture(TRUE, d, "hard")).max()
    assert same < 1e-12, same
    way, size, colour, far = reference.seen(got)
    way0, size0, colour0, far0 = reference.seen(TRUE)
    assert np.abs(way - way0).max() < 0.005
    assert abs(size / size0 - 1) < 0.01
    assert np.abs(colour - colour0).max() < 0.01
    assert far > 2 * far0                                  # and the distance is simply wrong
    return same, size / size0 - 1, far, far0


def draw(soft, hard, d, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def show(ax, image, title):
        ax.imshow(np.clip(image, 0, 1).reshape(n, n, 3) ** (1 / 2.2), interpolation="nearest")
        ax.set_title(title, fontsize=10), ax.axis("off")

    with plt.style.context("dark_background"):
        fig = plt.figure(figsize=(11.4, 7.4), dpi=150)
        grid = fig.add_gridspec(2, 3, height_ratios=[1, 0.95])
        show(fig.add_subplot(grid[0, 0]), reference.picture(TRUE, d), "The picture")
        show(fig.add_subplot(grid[0, 1]), reference.picture(START, d), "The start")
        show(fig.add_subplot(grid[0, 2]), reference.picture(soft, d), "The fit: all seven numbers")
        show(fig.add_subplot(grid[1, 0]), reference.picture(TRUE, d, "hard"), "A hard-edged picture")
        ax = fig.add_subplot(grid[1, 1:])
        # seen side on, in the plane through the camera and the ball's centre
        size = reference.seen(TRUE)[1]
        reach = 9.4
        for s in (-1, 1):
            ax.plot([0, reach], [0, s * reach * np.tan(np.arcsin(size))], color="#777777", lw=1)
        for ball, colour, name in ((TRUE, "#ff8a3d", "the ball"),
                                   (reference.farther(TRUE, 2), "#4da3ff", "twice as far, twice as big:\nthe same picture"),
                                   (hard, "#ffffff", "the fit")):
            far = reference.seen(ball)[3]
            ax.add_patch(plt.Circle((far, 0), ball["r"], fill=False, color=colour, lw=2,
                                    ls="--" if ball is hard else "-"))
            ax.plot([], [], color=colour, lw=2, ls="--" if ball is hard else "-", label=name)
        ax.plot(0, 0, ">", color="white", ms=9)
        ax.text(0, -0.42, "camera", ha="center", fontsize=9)
        ax.set_aspect("equal"), ax.set_xlim(-0.5, reach), ax.set_ylim(-1.9, 2.9)
        ax.set_xlabel("distance"), ax.set_yticks([])
        ax.legend(frameon=False, loc="upper left", ncols=3, fontsize=9)
        ax.set_title("What made the hard-edged picture? Anything that fills the cone", fontsize=10)
        fig.tight_layout()
        fig.savefig(here / "raytrace.png")
    print(f"wrote {here / 'raytrace.png'}")


def main():
    n = 32
    d = reference.rays(n)
    w, soft = solve(reference.picture(TRUE, d), d)
    print(w)
    print(f"all seven numbers to {check_soft(w, soft):.0e}")
    _, hard = solve(reference.picture(TRUE, d, "hard"), d)
    same, size, far, far0 = check_hard(hard, d)
    print(f"hard edge: a ball twice as far and twice as big differs by {same:.0e}; "
          f"apparent size off {size:+.1%}, distance {far:.2f} against {far0:.2f}")
    if "--no-plot" not in sys.argv:
        draw(soft, hard, d, n)


if __name__ == "__main__":
    main()
