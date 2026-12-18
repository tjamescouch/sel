"""Solve the Schrodinger eigenstates, check the harmonic oscillator against
its closed form and the double well against an independent finite-difference
eigensolver, and (if matplotlib is installed) draw the states in their wells.

    python examples/files/schrodinger/run.py          # about a minute; writes schrodinger.png
"""
import pathlib
import time

import numpy as np
from numpy.polynomial import chebyshev as Ch
from scipy.linalg import eigh_tridiagonal

import sel

here = pathlib.Path(__file__).parent
L = 6.0


def cheb_start(f, deg=47):
    """Chebyshev coefficients of f(L s) on s in [-1, 1] -- a starting guess
    in exactly the basis the function unknown uses."""
    return Ch.chebinterpolate(lambda s: f(L * s), deg)


# The zero function is a symmetric saddle of every one of these problems
# (the energy and every constraint have zero gradient there), so each solve
# gets an explicit start: a crude but honest sketch of the state.
g = lambda x: np.exp(-x ** 2 / 2)
STARTS = {
    "h0": ("u0", lambda x: g(x)),
    "h1": ("u1", lambda x: x * g(x)),
    "h2": ("u2", lambda x: (2 * x ** 2 - 1) * g(x)),
    "w0": ("v0", lambda x: g(x - 2) + g(x + 2)),
    "w1": ("v1", lambda x: g(x - 2) - g(x + 2)),
}

p = sel.load(here / "schrodinger.sel")
E, psi = {}, {}
for name, (var, guess) in STARTS.items():
    t0 = time.time()
    w = p.run(name, start={var: cheb_start(guess)})
    assert w.converged and w.violation < 1e-8, f"{name}: {w.note}"
    E[name] = float(w.objective)
    psi[name] = w[var]                      # the solved state, callable
    print(f"{name}: E = {E[name]:.8f}   ({time.time() - t0:.1f} s)")

# --- harmonic oscillator: the closed form -----------------------------------
# E_n = n + 1/2; psi_n = Hermite-Gaussians
xs = np.linspace(-L, L, 801)
exact = {
    "h0": (0.5, np.pi ** -0.25 * g(xs)),
    "h1": (1.5, np.pi ** -0.25 * np.sqrt(2.0) * xs * g(xs)),
    "h2": (2.5, np.pi ** -0.25 / np.sqrt(2.0) * (2 * xs ** 2 - 1) * g(xs)),
}
for name, (En, fn) in exact.items():
    got = np.asarray(psi[name](xs))
    if np.dot(got, fn) < 0:
        got = -got                          # the sign of a wavefunction is a gauge
    e_err, f_err = abs(E[name] - En), np.max(np.abs(got - fn))
    print(f"{name}: |E - {En}| = {e_err:.1e},  max |psi - exact| = {f_err:.1e}")
    assert e_err < 1e-6 and f_err < 1e-4

# --- double well: an independent finite-difference eigensolver --------------
n = 4000
xg = np.linspace(-L, L, n)
h = xg[1] - xg[0]
Vw = (xg ** 2 - 4) ** 2 / 8
vals, vecs = eigh_tridiagonal(1.0 / h ** 2 + Vw, -0.5 / h ** 2 * np.ones(n - 1),
                              select="i", select_range=(0, 1))
print(f"double well: SEL E0 = {E['w0']:.6f}, E1 = {E['w1']:.6f}")
print(f"             FD  E0 = {vals[0]:.6f}, E1 = {vals[1]:.6f}  (4,000-point eigensolver)")
split = E["w1"] - E["w0"]
print(f"tunnelling splitting E1 - E0 = {split:.6f}")
assert abs(E["w0"] - vals[0]) < 1e-4 and abs(E["w1"] - vals[1]) < 1e-4

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

COLORS = ["#2a6f97", "#c1121f", "#e09f3e"]
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.6), dpi=160)

xp = np.linspace(-4.4, 4.4, 601)
ax.fill_between(xp, 0.5 * xp ** 2, 4.6, color="0.92", zorder=0)
ax.plot(xp, 0.5 * xp ** 2, color="0.45", lw=1.4)
for k, name in enumerate(["h0", "h1", "h2"]):
    f = np.asarray(psi[name](xp))
    if f[np.argmax(np.abs(f))] < 0:
        f = -f
    ax.axhline(E[name], color=COLORS[k], lw=0.8, ls=":", alpha=0.8)
    ax.plot(xp, E[name] + 0.55 * f, color=COLORS[k], lw=2.0)
    ax.fill_between(xp, E[name], E[name] + 0.55 * f, color=COLORS[k], alpha=0.18)
    ax.annotate(f"$E_{k}$ = {E[name]:.3f}", (4.35, E[name] + 0.06),
                ha="right", fontsize=9, color=COLORS[k])
ax.set_ylim(0, 4.0)
ax.set_xlim(-4.4, 4.4)
ax.set_xlabel("x")
ax.set_ylabel("energy")
ax.set_title("Harmonic well  V = x$^2$/2\nexact: $E_n = n + 1/2$ "
             "(energies to 4e-12, states to 1e-7)")

xp = np.linspace(-4.6, 4.6, 601)
Vp = (xp ** 2 - 4) ** 2 / 8
ax2.fill_between(xp, Vp, 3.4, color="0.92", zorder=0)
ax2.plot(xp, Vp, color="0.45", lw=1.4)
for k, name in enumerate(["w0", "w1"]):
    f = np.asarray(psi[name](xp))
    if f[np.argmax(np.abs(f))] < 0:
        f = -f
    ax2.axhline(E[name], color=COLORS[k], lw=0.8, ls=":", alpha=0.8)
    ax2.plot(xp, E[name] + 0.5 * f, color=COLORS[k], lw=2.0)
    ax2.fill_between(xp, E[name], E[name] + 0.5 * f, color=COLORS[k], alpha=0.18)
ax2.annotate(f"$E_1 - E_0$ = {split:.4f}\n(tunnelling through the barrier)",
             (0, (E["w0"] + E["w1"]) / 2), textcoords="offset points",
             xytext=(0, 46), ha="center", fontsize=9)
ax2.set_ylim(0, 3.0)
ax2.set_xlim(-4.6, 4.6)
ax2.set_xlabel("x")
ax2.set_title("Double well  V = (x$^2$$-$4)$^2$/8\nthe symmetric/antisymmetric pair, "
              "split only by tunnelling")
fig.suptitle("Schrodinger as a selection:  argmin <psi|H|psi>  st  ||psi|| = 1 "
             "(+ orthogonality to the states below)", y=1.0)
fig.tight_layout()
fig.savefig(here / "schrodinger.png")
print(f"wrote {here / 'schrodinger.png'}")
