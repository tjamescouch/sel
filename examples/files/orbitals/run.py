"""Solve the three lowest orbitals of a 3-D harmonic trap (an artificial
atom), check energies and wavefunctions against the closed forms, and (if
matplotlib is installed) draw the electron clouds in 3-D.

    python examples/files/orbitals/run.py          # a few minutes; writes orbitals.png
"""
import pathlib
import time

import numpy as np
from numpy.polynomial import chebyshev as Ch

import sel

here = pathlib.Path(__file__).parent
L, N = 4.0, 16


def cheb1(f):
    """1-D Chebyshev coefficients of f(L s) on s in [-1, 1]."""
    return Ch.chebinterpolate(lambda s: f(L * s), N - 1)


# starting guesses: rough sketches of each shell, as separable tensor
# products in exactly the basis the unknowns use (zero is a symmetric saddle)
g = lambda t: np.exp(-t ** 2 / 2)
tg = lambda t: t * g(t)
STARTS = {
    "s1": ("us", np.einsum("i,j,k->ijk", cheb1(g), cheb1(g), cheb1(g))),
    "p2": ("up", np.einsum("i,j,k->ijk", cheb1(g), cheb1(g), cheb1(tg))),
    "d3": ("ud", np.einsum("i,j,k->ijk", cheb1(tg), cheb1(tg), cheb1(g))),
}

p = sel.load(here / "orbitals.sel")
E, psi = {}, {}
for name, (var, C0) in STARTS.items():
    t0 = time.time()
    w = p.run(name, start={var: C0})
    assert w.converged and w.violation < 1e-8, f"{name}: {w.note}"
    E[name] = float(w.objective)
    psi[name] = w[var]
    print(f"{name}: E = {E[name]:.8f}   ({time.time() - t0:.0f} s)")

# the closed forms (trap frequency 1): E = 3/2, 5/2, 7/2 and
# Gaussian-times-polynomial orbitals
n = 72
xs = np.linspace(-3.4, 3.4, n)
X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
R2 = X ** 2 + Y ** 2 + Z ** 2
EXACT = {
    "s1": (1.5, np.pi ** -0.75 * np.exp(-R2 / 2)),
    "p2": (2.5, np.pi ** -0.75 * np.sqrt(2.0) * Z * np.exp(-R2 / 2)),
    "d3": (3.5, np.pi ** -0.75 * 2.0 * X * Y * np.exp(-R2 / 2)),
}
F = {}
for name, (En, ref) in EXACT.items():
    f = np.asarray(psi[name](X, Y, Z))
    if np.sum(f * ref) < 0:
        f = -f                         # the sign of a wavefunction is a gauge
    F[name] = f
    e_err, f_err = abs(E[name] - En), np.max(np.abs(f - ref))
    print(f"{name}: |E - {En}| = {e_err:.1e},  max |psi - exact| = {f_err:.1e}")
    assert e_err < 1e-3 and f_err < 5e-3

h3 = (xs[1] - xs[0]) ** 3
print(f"orthogonality on the grid: <p|s> = {np.sum(F['p2'] * F['s1']) * h3:.1e}, "
      f"<d|p> = {np.sum(F['d3'] * F['p2']) * h3:.1e}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

# the orbital view: the electron cloud itself -- points drawn from |psi|^2,
# coloured by the sign of psi, with the densest half drawn again as the core
rng = np.random.default_rng(0)
cell = xs[1] - xs[0]
fig = plt.figure(figsize=(13.2, 5.0), dpi=160)
TITLES = {"s1": "1s", "p2": "2p$_z$", "d3": "3d$_{xy}$"}
VIEWS = {"s1": (18, -60), "p2": (14, -60), "d3": (52, -40)}
for k, name in enumerate(STARTS):
    f = F[name]
    prob = (f ** 2).ravel()
    idx = rng.choice(prob.size, size=16000, p=prob / prob.sum())
    pts = np.stack([X.ravel()[idx], Y.ravel()[idx], Z.ravel()[idx]], axis=1)
    pts += rng.uniform(-cell / 2, cell / 2, pts.shape)
    sgn = f.ravel()[idx] >= 0
    ax = fig.add_subplot(1, 3, k + 1, projection="3d")
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
               c=np.where(sgn, "#2a6f97", "#c1121f"), s=3.4, alpha=0.5,
               linewidths=0, depthshade=True)
    core = prob[idx] > np.quantile(prob[idx], 0.55)
    ax.scatter(pts[core, 0], pts[core, 1], pts[core, 2],
               c=np.where(sgn[core], "#174a68", "#8c0d18"), s=4.4, alpha=0.75,
               linewidths=0, depthshade=True)
    ax.set_xlim(-3.1, 3.1), ax.set_ylim(-3.1, 3.1), ax.set_zlim(-3.1, 3.1)
    ax.set_box_aspect((1, 1, 1), zoom=1.32)
    ax.set_axis_off()
    ax.view_init(elev=VIEWS[name][0], azim=VIEWS[name][1])
    ax.set_title(f"{TITLES[name]}    E = {E[name]:.3f}", y=-0.05, fontsize=13)
fig.suptitle("The orbitals of an artificial atom -- each one a selection:  "
             "argmin <psi|H|psi>  st  ||psi|| = 1, orthogonal to the shells below\n"
             "16,000 draws from each solved orbital's own |psi|$^2$; blue psi > 0, red psi < 0",
             y=0.99, fontsize=11)
fig.subplots_adjust(left=0, right=1, top=0.9, bottom=0.05, wspace=0)
fig.savefig(here / "orbitals.png")
print(f"wrote {here / 'orbitals.png'}")
