"""A magnetic pendulum: a damped pendulum over three magnets, released at rest
from every pixel. The colour is the magnet it ends over and the brightness how
soon it settled there. Checked against the same scheme in numpy and against an
adaptive Runge-Kutta integration (reference.py, sel-free).

    python examples/files/magnet/run.py
"""
import pathlib

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
N, BAND = 640, 40          # the picture, and the rows computed at a time
STEPS, DT, EVERY, HALF = 1500, 0.03, 100, 2.4


def solve(n=N, band=BAND):
    """Every row's snapshots, a band of rows at a time: a recurrence keeps
    its whole trajectory, and the whole picture at once is about 20 GB."""
    p = sel.load(here / "magnet.sel").edit(n=f"n = {n}", r=f"r = {band}")
    sx, sy = [], []
    for i0 in range(0, n, band):
        q = p.edit(i0=f"i0 = {i0}")
        sx.append(np.asarray(q.eval("sx"), float))
        sy.append(np.asarray(q.eval("sy"), float))
    return np.concatenate(sx, axis=1), np.concatenate(sy, axis=1)


def check(sx, sy):
    n = sx.shape[1]
    home, dist = reference.home(sx[-1], sy[-1])
    share = np.bincount(home.ravel(), minlength=3) / home.size
    print(f"{n} by {n}: every point is within {dist.max():.3f} of a magnet at the end; "
          f"shares {np.round(share, 4)}")
    assert dist.max() < 0.1                      # all have settled

    # 1. the same scheme in numpy, on four bands of rows
    rows = np.r_[0:8, n // 4:n // 4 + 8, n // 2 - 4:n // 2 + 4, n - 8:n]
    x0, y0 = reference.grid(n, HALF, rows)
    ex, ey = reference.euler(x0, y0, STEPS, DT, EVERY)
    err = max(np.abs(sx[:, rows] - ex).max(), np.abs(sy[:, rows] - ey).max())
    print(f"same scheme in numpy, {len(rows)} rows: max difference {err:.1e}")
    assert err < 1e-6

    # 2. the picture's own symmetries. Mirror in y: magnets 1 and 2 swap.
    mirror = (home == np.array([0, 2, 1])[home[::-1]]).mean()
    #    A turn by 120 degrees takes each magnet to the next. The grid does not
    #    turn onto itself, so points beside a basin's edge may differ.
    jj, ii = np.meshgrid(np.arange(n), np.arange(n))
    x = -HALF + 2 * HALF * jj / (n - 1)
    y = HALF - 2 * HALF * ii / (n - 1)
    c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    xr, yr = c * x - s * y, s * x + c * y
    jr = np.rint((xr + HALF) * (n - 1) / (2 * HALF)).astype(int)
    ir = np.rint((HALF - yr) * (n - 1) / (2 * HALF)).astype(int)
    ok = x ** 2 + y ** 2 < 2.3 ** 2
    turn = (home[ir[ok], jr[ok]] == (home[ok] + 1) % 3).mean()
    print(f"mirror symmetry holds on {mirror:.4f} of points, the 120-degree turn on {turn:.4f}")
    assert mirror == 1.0 and turn > 0.95

    # 3. a different method: adaptive Runge-Kutta from 200 of the starting points
    rng = np.random.default_rng(0)
    pts = rng.integers(0, n, (200, 2))
    same = 0
    for i, j in pts:
        fx, fy = reference.settle(x[i, j], y[i, j], STEPS * DT)
        same += int(reference.home(np.array(fx), np.array(fy))[0] == home[i, j])
    print(f"adaptive Runge-Kutta ends over the same magnet from {same} of {len(pts)} points")
    assert same >= 0.93 * len(pts)
    return home


def draw(sx, sy, home):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    hx, hy = reference.MAGNETS[home, 0], reference.MAGNETS[home, 1]
    settle = np.exp(-((sx - hx) ** 2 + (sy - hy) ** 2) / 0.12).mean(0)   # 1: went straight home
    pal = np.array([[255, 176, 59], [38, 166, 154], [214, 69, 110]]) / 255.0   # amber, teal, rose
    img = pal[home] * (0.10 + 0.90 * settle ** 1.4)[..., None]

    fig, ax = plt.subplots(figsize=(6.4, 6.9), dpi=160)
    ax.imshow(np.clip(img, 0, 1), extent=(-HALF, HALF, -HALF, HALF), interpolation="lanczos")
    ax.scatter(reference.MAGNETS[:, 0], reference.MAGNETS[:, 1], s=26, c="white",
               edgecolors="black", linewidths=0.8, zorder=3)
    ax.set_axis_off()
    ax.set_title("Magnetic pendulum: which magnet each starting point ends over\n"
                 "(brighter: settled sooner)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig(here / "magnet.png", facecolor=fig.get_facecolor())
    print(f"wrote {here / 'magnet.png'}")


if __name__ == "__main__":
    sx, sy = solve()
    draw(sx, sy, check(sx, sy))
