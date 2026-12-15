"""Solve two fans of geodesics -- the induced metric of a Gaussian bump and
the Poincare half-plane -- check the bump fan against scipy's solve_bvp on
the geodesic ODE and the hyperbolic fan against the closed forms, and (if
matplotlib is installed) draw both geometries.

    python examples/geodesic/run.py         # about 15 s; writes geodesic.png
"""
import pathlib
import time

import numpy as np
from scipy.integrate import solve_bvp

import sel

here = pathlib.Path(__file__).parent

# --- the bump fan: parallel rays lensed around a hill
K, T = 24, 128
AMP, S = 0.55, 0.45
ys = np.linspace(-1.05, 1.05, K)
PA = np.stack([-1.6 * np.ones(K), ys], 1)
PB = np.stack([+1.6 * np.ones(K), ys], 1)
ts = np.linspace(0, 1, T + 1)
line = (1 - ts)[None, :, None] * PA[:, None] + ts[None, :, None] * PB[:, None]

p = sel.load(here / "bump.sel",
             data=dict(Pa=PA, Pb=PB, T1=T + 1, T=T, K=K, amp=AMP, s=S))
t0 = time.time()
w = p.run("geo", start={"p": line})
print(w)
path = np.asarray(w["p"])
print(f"[bump fan: {K} geodesics, {K * (T + 1) * 2} unknowns, "
      f"{time.time() - t0:.1f} s]")
assert w.converged


def hfun(x, y):
    return AMP * np.exp(-(x ** 2 + y ** 2) / (2 * S ** 2))


def geodesic_ode(t, z):
    """The geodesic equation of a graph metric, with its closed-form
    Christoffels: Gamma^c_ab = h_c h_ab / (1 + |grad h|^2)."""
    x, y, vx, vy = z
    h = hfun(x, y)
    hx, hy = -x / S ** 2 * h, -y / S ** 2 * h
    hxx = (-1 / S ** 2 + x ** 2 / S ** 4) * h
    hyy = (-1 / S ** 2 + y ** 2 / S ** 4) * h
    hxy = x * y / S ** 4 * h
    quad = hxx * vx ** 2 + 2 * hxy * vx * vy + hyy * vy ** 2
    den = 1 + hx ** 2 + hy ** 2
    return np.vstack([vx, vy, -hx * quad / den, -hy * quad / den])


errs = []
for k in range(K):
    def bc(za, zb, k=k):
        return np.array([za[0] - PA[k, 0], za[1] - PA[k, 1],
                         zb[0] - PB[k, 0], zb[1] - PB[k, 1]])
    guess = np.vstack([path[k].T, np.gradient(path[k], ts, axis=0).T])
    sol = solve_bvp(geodesic_ode, bc, ts, guess, tol=1e-10, max_nodes=40000)
    assert sol.success
    errs.append(np.abs(sol.sol(ts)[:2].T - path[k]).max())
print(f"bump fan vs solve_bvp on the geodesic ODE: max |diff| = {max(errs):.2e}")
assert max(errs) < 1e-3

# --- the hyperbolic fan: one source, many targets, closed forms
Kh = 9
HA = np.tile([[-2.0, 0.4]], (Kh, 1))
HB = np.stack([np.linspace(-0.9, 2.3, Kh), np.full(Kh, 0.4)], 1)
HB[:, 1] = np.linspace(0.35, 1.5, Kh)
hline = (1 - ts)[None, :, None] * HA[:, None] + ts[None, :, None] * HB[:, None]
ph = sel.load(here / "halfplane.sel",
              data=dict(Pa=HA, Pb=HB, T1=T + 1, T=T, K=Kh))
wh = ph.run("geo", start={"p": hline})
hpath = np.asarray(wh["p"])
assert wh.converged

# each geodesic lies on a circle centred on the x-axis...
circ = []
for k in range(Kh):
    (xa, ya), (xb, yb) = HA[k], HB[k]
    c = (xb ** 2 + yb ** 2 - xa ** 2 - ya ** 2) / (2 * (xb - xa))
    r = np.hypot(xa - c, ya)
    circ.append(np.abs(np.hypot(hpath[k, :, 0] - c, hpath[k, :, 1]) - r).max())
# ...and the fan's total energy is the hyperbolic distances, squared / T
d_exact = np.arccosh(1 + ((HB[:, 0] - HA[:, 0]) ** 2 + (HB[:, 1] - HA[:, 1]) ** 2)
                     / (2 * HA[:, 1] * HB[:, 1]))
E_exact = float((d_exact ** 2).sum() / T)
print(f"half-plane fan: max distance from the exact circles {max(circ):.2e}; "
      f"energy {wh.objective:.6f} vs closed form {E_exact:.6f}")
assert max(circ) < 2e-3
assert abs(wh.objective - E_exact) < 1e-3 * E_exact

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

fig = plt.figure(figsize=(12.8, 6.0), dpi=160)

ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.computed_zorder = False
g = np.linspace(-1.7, 1.7, 160)
GX, GY = np.meshgrid(g, g, indexing="ij")
ax.plot_surface(GX, GY, hfun(GX, GY), cmap="magma", rstride=2, cstride=2,
                lw=0, antialiased=True, alpha=0.95, zorder=1)
for k in range(K):
    x, y = path[k, :, 0], path[k, :, 1]
    ax.plot(x, y, hfun(x, y) + 0.014, color="white", lw=1.4,
            alpha=0.95, zorder=10)
ax.set_zlim(0, 1.0)
ax.set_axis_off()
ax.view_init(elev=52, azim=-90)
ax.set_box_aspect((1, 1, 0.5), zoom=1.32)
ax.set_title("parallel rays lensed by the metric of a hill\n"
             "(every curve 3e-5 from scipy's geodesic-ODE solve)",
             fontsize=10, color="0.3", y=0.92)

ax2 = fig.add_subplot(1, 2, 2)
th = np.linspace(0, np.pi, 300)
for k in range(Kh):
    (xa, ya), (xb, yb) = HA[k], HB[k]
    c = (xb ** 2 + yb ** 2 - xa ** 2 - ya ** 2) / (2 * (xb - xa))
    r = np.hypot(xa - c, ya)
    ax2.plot(c + r * np.cos(th), r * np.sin(th), color="0.85", lw=0.9, zorder=1)
    ax2.plot(hpath[k, :, 0], hpath[k, :, 1], color=plt.get_cmap("magma")(0.15 + 0.07 * k),
             lw=2.0, zorder=3)
ax2.scatter(*HA[0], s=40, color="#2a6f97", zorder=5)
ax2.scatter(HB[:, 0], HB[:, 1], s=18, color="0.2", zorder=5)
ax2.axhline(0, color="0.3", lw=1.2)
ax2.set_xlim(-3.1, 3.3), ax2.set_ylim(-0.05, 2.1)
ax2.set_aspect("equal")
ax2.set_axis_off()
ax2.set_title("the same program in the Poincare half-plane\n"
              "(grey: the exact circles centred on the boundary)",
              fontsize=10, color="0.3")

fig.suptitle("geodesics as one selection:  argmin sum g_ab(x) v^a v^b  --  "
             "the metric tensor is the program", y=0.99)
fig.subplots_adjust(left=0.0, right=1.0, top=0.86, bottom=0.02, wspace=0.02)
fig.savefig(here / "geodesic.png")
print(f"wrote {here / 'geodesic.png'}")
