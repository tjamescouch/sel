"""Solve the charged trefoil's potential, check the energy and the field
against an independent DST spectral solve of the same Poisson problem, and
(if matplotlib is installed) draw the knot over a slice of its potential.

    python examples/files/trefoil/run.py          # a minute or two; writes trefoil.png
"""
import pathlib
import time

import numpy as np
from scipy.fft import dstn, idstn

import sel

here = pathlib.Path(__file__).parent

# the trefoil curve, scaled into the unit box
M, SIGMA = 120, 0.08
t = np.linspace(0, 2 * np.pi, M, endpoint=False)
cx = 0.5 + 0.13 * (np.sin(t) + 2 * np.sin(2 * t))
cy = 0.5 + 0.13 * (np.cos(t) - 2 * np.cos(2 * t))
cz = 0.5 + 0.22 * (-np.sin(3 * t))
DATA = dict(cx=cx, cy=cy, cz=cz, s=SIGMA, M=float(M))

t0 = time.time()
p = sel.Program((here / "trefoil.sel").read_text())   # the curve is in the program
w = p.run("field")
print(w)
print(f"[solved in {time.time() - t0:.1f} s]")
u = w.fn("u", grid=True)

# independent reference: the same -lap u = rho with zero walls, solved by a
# sine (DST-I) spectral method on a 64^3 grid of the same charge density
n = 64
g = np.arange(1, n + 1) / (n + 1)
X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
rho = np.zeros_like(X)
for k in range(M):
    rho += np.exp(-((X - cx[k]) ** 2 + (Y - cy[k]) ** 2 + (Z - cz[k]) ** 2)
                  / (2 * SIGMA ** 2))
rho /= M
# -lap is diagonal in the sine basis with eigenvalue (pi m)^2 per axis, and
# dstn/idstn (type 1) are exact inverses, so no scale factors appear
lam = (np.pi * np.arange(1, n + 1)) ** 2
U_ref = idstn(dstn(rho, type=1)
              / (lam[:, None, None] + lam[None, :, None] + lam[None, None, :]), type=1)
h = 1.0 / (n + 1)
E_ref = float(-0.5 * np.sum(rho * U_ref) * h ** 3)
print(f"energy: SEL {w.objective:.6e}, DST reference {E_ref:.6e} "
      f"(each carries its own discretisation error)")
assert abs(w.objective - E_ref) < 0.02 * abs(E_ref)

mid = n // 2 - 1          # grid point nearest the centre
centre_sel = float(np.asarray(u(g[mid], g[mid], g[mid])))
centre_ref = float(U_ref[mid, mid, mid])
print(f"u(centre): SEL {centre_sel:.6f}, DST {centre_ref:.6f}")
assert abs(centre_sel - centre_ref) < 0.02 * abs(centre_ref)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

plt.style.use("dark_background")
ns = 160
xs = np.linspace(0, 1, ns)
XS, YS = np.meshgrid(xs, xs, indexing="ij")
slice_u = np.asarray(u(XS, YS, 0.5))

fig = plt.figure(figsize=(8.6, 7.4), dpi=160)
ax = fig.add_subplot(projection="3d")
ax.computed_zorder = False
levels = np.linspace(0.0, slice_u.max(), 24)
ax.contourf(XS, YS, slice_u, levels=levels, zdir="z", offset=0.0,
            cmap="magma", zorder=1)
tt = np.linspace(0, 2 * np.pi, 600)
kx = 0.5 + 0.13 * (np.sin(tt) + 2 * np.sin(2 * tt))
ky = 0.5 + 0.13 * (np.cos(tt) - 2 * np.cos(2 * tt))
kz = 0.5 + 0.22 * (-np.sin(3 * tt))
ax.plot(kx, ky, kz, color="#4fb3f0", lw=3.6, zorder=10, solid_capstyle="round")
ax.plot(kx, ky, np.zeros_like(kz), color="0.55", lw=1.0, alpha=0.55, zorder=2)
ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_zlim(0, 0.9)
ax.set_axis_off()
ax.set_title("The charged trefoil:  u = argmin int (0.5 |grad u|^2 - rho u)\n"
             "floor: the potential on the slice z = 1/2; grey: the knot's shadow",
             y=0.98)
ax.view_init(elev=48, azim=-55)
ax.set_box_aspect((1, 1, 0.72), zoom=1.02)
fig.subplots_adjust(left=0, right=1, top=1.0, bottom=0)
fig.savefig(here / "trefoil.png")
print(f"wrote {here / 'trefoil.png'}")
