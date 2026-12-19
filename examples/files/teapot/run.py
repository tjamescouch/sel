"""Render the teapot in sel and hold it to a brute-force tracer.

    python examples/files/teapot/run.py          # about twenty seconds; writes teapot.png
"""
import pathlib
import sys

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent


def setup(width, height, shift=(0.0, 0.0)):
    dx, dy, dz = reference.rays(width, height, shift).T
    return sel.Program((here / "teapot.sel").read_text(), data={"dx": dx, "dy": dy, "dz": dz})


def read(p, *names):
    return np.stack([np.asarray(p.eval(n)) for n in names], axis=-1)


def check(p, width, height, sample=1500):
    """The field, where each ray lands, and the normal there."""
    rng = np.random.default_rng(0)
    q = rng.uniform([-1.6, -0.6, -1.3], [1.9, 1.1, 1.3], (5000, 3))
    field = np.abs(np.asarray(p.fn("pot", grid=True)(*q.T)) - reference.pot(q)).max()
    assert field < 1e-12, field

    # walking 0.9 of the distance is safe while the field climbs no faster than 1/0.9
    h = 1e-5
    slope = np.linalg.norm([(reference.scene(q + h * e) - reference.scene(q - h * e)) / (2 * h)
                            for e in np.eye(3)], axis=0)[reference.scene(q) > 0].max()
    assert slope < 1 / 0.9, slope

    d = reference.rays(width, height)
    pick = rng.choice(len(d), sample, replace=False)
    t, hit = read(p, "t")[pick, 0], read(p, "hit")[pick, 0] > 0
    true = reference.first_hit(d[pick])
    missed = int((np.isfinite(true) != hit).sum())       # rays that graze an edge
    assert missed <= sample // 500, missed
    both = hit & np.isfinite(true)
    gap = np.abs(t - true)[both]
    assert np.median(gap) < 1e-6 and gap.max() < 0.02, gap.max()
    at = reference.EYE + t[both, None] * d[pick][both]
    turn = np.abs(read(p, "nx", "ny", "nz")[pick][both] - reference.normals(at)).max()
    assert turn < 1e-5, turn
    return field, slope, missed, np.median(gap), gap.max(), turn


def draw(width=720, height=540):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    shape = (height, width, 3)
    shots = [setup(width, height, (a, b)) for a in (-0.25, 0.25) for b in (-0.25, 0.25)]
    img = np.mean([read(p, "red", "green", "blue") for p in shots], axis=0).reshape(shape)
    p = shots[0]
    hit = read(p, "hit")
    nrm = ((0.5 + 0.5 * read(p, "nx", "ny", "nz")) * hit).reshape(shape)
    light = (read(p, "shadow") * read(p, "ao") * hit).reshape(height, width)
    with plt.style.context("dark_background"):
        fig = plt.figure(figsize=(11.4, 5.9), dpi=150)
        grid = fig.add_gridspec(2, 2, width_ratios=[2.06, 1], left=0.01, right=0.99,
                                top=0.94, bottom=0.01, wspace=0.02, hspace=0.12)
        for cell, image, title in ((grid[:, 0], img, "Every part a formula, welded by a soft minimum"),
                                   (grid[0, 1], nrm, "Normals: the derivative of the distance"),
                                   (grid[1, 1], light, "Light left after shadow and dark corners")):
            ax = fig.add_subplot(cell)
            ax.imshow(image, cmap="gray", vmin=0, vmax=1), ax.axis("off")
            ax.set_title(title, fontsize=10)
        fig.savefig(here / "teapot.png")
    print(f"wrote {here / 'teapot.png'}")


def main():
    size = (480, 360)
    field, slope, missed, mid, worst, turn = check(setup(*size), *size)
    print(f"field against numpy {field:.0e}; steepest slope outside {slope:.4f}")
    print(f"1500 rays against brute force: {missed} disagree on hit or miss; "
          f"distance off by {mid:.0e} typically, {worst:.0e} at worst; normals by {turn:.0e}")
    if "--no-plot" not in sys.argv:
        draw()


if __name__ == "__main__":
    main()
