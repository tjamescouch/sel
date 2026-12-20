"""Solve the Stokes flow, check the velocity field against the manufactured
streamfunction's closed form, and (if matplotlib is installed) draw the
streamlines.

    python examples/files/stokes/run.py          # about a minute; writes stokes.png
"""
import pathlib
import time

import numpy as np

import sel

here = pathlib.Path(__file__).parent

t0 = time.time()
p = sel.load(here / "stokes.sel")
w = p.run("stokes")
print(w)
print(f"[solved in {time.time() - t0:.1f} s]")
assert w.converged and w.violation <= 1e-8

# the exact field, by hand this time: u* = (psi_y, -psi_x)
xi = lambda t: t * (1 - t)
dxi = lambda t: 1 - 2 * t
h = lambda x: np.sin(2 * np.pi * x)
dh = lambda x: 2 * np.pi * np.cos(2 * np.pi * x)
us1 = lambda x, y: xi(x) ** 2 * h(x) * 2 * xi(y) * dxi(y)
us2 = lambda x, y: -(2 * xi(x) * dxi(x) * h(x) + xi(x) ** 2 * dh(x)) * xi(y) ** 2

n = 48
xs = np.linspace(0, 1, n)
X, Y = np.meshgrid(xs, xs, indexing="ij")
u1 = np.asarray(w.fn("u1", grid=True)(X, Y))
u2 = np.asarray(w.fn("u2", grid=True)(X, Y))
err = max(np.max(np.abs(u1 - us1(X, Y))), np.max(np.abs(u2 - us2(X, Y))))
print(f"max |u - u*| over a {n}x{n} grid: {err:.2e}")
assert err < 1e-8

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

plt.style.use("dark_background")
speed = np.sqrt(u1 ** 2 + u2 ** 2)
fig, ax = plt.subplots(figsize=(8.0, 6.6), dpi=160)
# streamplot wants (row, col) = (y, x): transpose the ij-indexed fields
strm = ax.streamplot(xs, xs, u1.T, u2.T, color=speed.T, cmap="cool",
                     density=1.6, linewidth=1.2, arrowsize=1.1)
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_aspect("equal")
ax.set_title("Stokes flow:  argmin dissipation  st  div(u)(x, y) = 0\n"
             f"two counter-rotating vortices; max |u - exact| = {err:.1e}")
fig.colorbar(strm.lines, ax=ax, fraction=0.046, pad=0.03, label="speed |u|")
fig.tight_layout()
fig.savefig(here / "stokes.png")
print(f"wrote {here / 'stokes.png'}")
