"""Solve Maxwell's equations in tensor form for a radiating dipole, verify
the covariant contractions (eta, epsilon) against the component equations,
check the whole field against an independent FDTD (Yee) solve, and (if
matplotlib is installed) draw the light cone the selection found.

    python examples/maxwell/run.py          # about 2 minutes; writes maxwell.png
"""
import pathlib
import time

import numpy as np

import sel

here = pathlib.Path(__file__).parent

OM = 2 * np.pi * 2.0          # the dipole rings twice per light-crossing
SIG = 0.1
TEND = 0.5                    # half a light-crossing: no reflections yet

EPS = np.zeros((3, 3, 3))     # the Levi-Civita tensor
for i, j, k, s in [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1),
                   (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)]:
    EPS[i, j, k] = s

p = sel.load(here / "maxwell.sel",
             data=dict(om=OM, sg=SIG, Tend=TEND,
                       eta=np.diag([-1.0, 1.0, 1.0]), eps=EPS))
t0 = time.time()
w = p.run("em")
print(w)
print(f"[{time.time() - t0:.1f} s: three Chebyshev fields, "
      f"{3 * 12 * 16 * 16:,} coefficients, one spacetime integral]")
assert w.converged

# --- check 1: the program's index contractions (eta eta F, 1/2 eps F)
# equal explicit numpy einsums of the same solved tensor
ETA = np.diag([-1.0, 1.0, 1.0])
Ffn, Fup, Ftil = w.fn("F"), w.fn("Fup"), w.fn("Ftil")
err = 0.0
for (t, x, y) in [(0.11, 0.3, 0.55), (0.27, 0.62, 0.41), (0.44, 0.48, 0.7)]:
    Fm = np.asarray(Ffn(t, x, y))
    err = max(err, np.abs(Fm + Fm.T).max(),
              np.abs(np.asarray(Fup(t, x, y))
                     - np.einsum("mp,nq,pq->mn", ETA, ETA, Fm)).max(),
              np.abs(np.asarray(Ftil(t, x, y))
                     - 0.5 * np.einsum("mpq,pq->m", EPS, Fm)).max())
print(f"F antisymmetric; eta/epsilon contractions vs numpy einsum: "
      f"max |diff| = {err:.2e}")
assert err < 1e-12

# --- check 2: an independent FDTD solve (Yee leapfrog, 240x240, PEC walls)
N = 240
dx = 1.0 / N
steps = int(round(TEND / (0.4 * dx)))
dt = TEND / steps
xe, xn = (np.arange(N) + 0.5) * dx, np.arange(N + 1) * dx
ye, yn = (np.arange(N) + 0.5) * dx, np.arange(N + 1) * dx


def G(x, y):
    return np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) / (2 * SIG ** 2))


GEx = G(xe[:, None], yn[None, :])
Ex, Ey, Bz = np.zeros((N, N + 1)), np.zeros((N + 1, N)), np.zeros((N, N))
t0 = time.time()
for n in range(steps):
    Bz += dt * ((Ex[:, 1:] - Ex[:, :-1]) / dx - (Ey[1:, :] - Ey[:-1, :]) / dx)
    t_mid = (n + 0.5) * dt
    Ex[:, 1:-1] += dt * ((Bz[:, 1:] - Bz[:, :-1]) / dx
                         - np.sin(OM * t_mid) * GEx[:, 1:-1])
    Ey[1:-1, :] += dt * (-(Bz[1:, :] - Bz[:-1, :]) / dx)
print(f"FDTD reference: {steps} Yee steps on a {N}x{N} grid, "
      f"{time.time() - t0:.1f} s")

f1 = w.fn("f1", grid=True)
f2 = w.fn("f2", grid=True)
f3 = w.fn("f3", grid=True)
ones = np.ones
Ex_s = np.asarray(f1(np.full((N, N + 1), TEND), xe[:, None] * ones((1, N + 1)),
                     ones((N, 1)) * yn[None, :]))
Ey_s = np.asarray(f2(np.full((N + 1, N), TEND), xn[:, None] * ones((1, N)),
                     ones((N + 1, 1)) * ye[None, :]))
Bz_s = -np.asarray(f3(np.full((N, N), TEND - dt / 2), xe[:, None] * ones((1, N)),
                      ones((N, 1)) * ye[None, :]))
for name, a, b in [("Ex", Ex_s, Ex), ("Ey", Ey_s, Ey), ("Bz", Bz_s, Bz)]:
    rel = np.linalg.norm(a - b) / np.linalg.norm(b)
    print(f"  {name}: relative L2 difference {rel:.2e}")
    assert rel < 2e-2

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

fig, (axc, axs) = plt.subplots(1, 2, figsize=(12.6, 6.2), dpi=160,
                               gridspec_kw={"width_ratios": [1, 1.08]})

# the light cone: Ex broadside (on the slice x = 1/2), over all of spacetime
nt, ny = 220, 220
tg = np.linspace(0, TEND, nt)
yg = np.linspace(0, 1, ny)
TT, YY = np.meshgrid(tg, yg, indexing="ij")
cone = np.asarray(f1(TT, np.full_like(TT, 0.5), YY))
v = np.abs(cone).max()
axc.imshow(cone, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v,
           extent=[0, 1, 0, TEND], aspect="auto")
for sgn in (-1, 1):
    axc.plot([0.5, 0.5 + sgn * TEND], [0, TEND], "--", color="0.25", lw=1.1)
axc.set_xlabel("y"), axc.set_ylabel("t")
axc.set_title("the light cone, found not imposed:\nEx(t, x = 1/2, y); "
              "dashed: speed-of-light rays", fontsize=10, color="0.3")

# the final snapshot: B with the E field over it
ng = 160
g = np.linspace(0, 1, ng)
GX, GY = np.meshgrid(g, g, indexing="ij")
tt = np.full_like(GX, TEND)
B = -np.asarray(f3(tt, GX, GY))
v = np.abs(B).max()
axs.imshow(B.T, origin="lower", cmap="RdBu_r", vmin=-v, vmax=v,
           extent=[0, 1, 0, 1])
qs = np.linspace(0.04, 0.96, 24)
QX, QY = np.meshgrid(qs, qs, indexing="ij")
tq = np.full_like(QX, TEND)
U = np.asarray(f1(tq, QX, QY))
V = np.asarray(f2(tq, QX, QY))
axs.quiver(QX, QY, U, V, color="0.15", width=0.0024, scale=0.55)
axs.set_xlim(0, 1), axs.set_ylim(0, 1)
axs.set_aspect("equal"), axs.set_xticks([]), axs.set_yticks([])
axs.set_title("t = 1/2: the magnetic field, the electric field over it\n"
              "(FDTD, a different discretisation, is 1e-3 away)",
              fontsize=10, color="0.3")

fig.suptitle("Maxwell in tensor form:  d_mu F^{mu nu} = J^nu,  "
             "d_mu Ftil^mu = 0  --  solved for the tensor F, as one "
             "spacetime least-squares selection", y=0.98)
fig.subplots_adjust(left=0.06, right=0.99, top=0.85, bottom=0.08, wspace=0.1)
fig.savefig(here / "maxwell.png")
print(f"wrote {here / 'maxwell.png'}")
