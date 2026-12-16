"""A rotating Bose-Einstein condensate: bec.sel minimises the rotating-frame
Gross-Pitaevskii energy over a complex order parameter and the vortex lattice
nucleates on its own. The checks re-measure everything independently: the L2
norm and the energy by trapezoid rule, and the topological winding of the
phase around every core the solver was never told to make.

    python examples/bec/run.py            # writes bec.png
"""
import argparse
import pathlib
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
OMEGA, G = 0.88, 80.0
DEG = 17                                   # cheb(18, 18)


def setup():
    # an asymmetric seed breaks the u = v = 0 saddle and the rotational
    # symmetry, letting vortices nucleate; the minimiser does the rest
    u0 = reference.cheb_coeffs(
        lambda x, y: 0.4 * np.exp(-(x**2 + y**2) / 3.5)
        * (1.0 + 0.15 * x - 0.10 * y**2), DEG)
    v0 = reference.cheb_coeffs(
        lambda x, y: 0.4 * np.exp(-(x**2 + y**2) / 3.5)
        * (0.20 * y + 0.10 * (x**2 - y**2)), DEG)
    return u0, v0


def solve(u0, v0):
    p = sel.load(here / "bec.sel", data={"omega": OMEGA, "g": G})
    t0 = time.time()
    w = p.run("bec", start={"u": u0, "v": v0})
    print(f"objective {float(w.objective):.4f} in {time.time() - t0:.0f} s, "
          f"converged={w.converged}, constraint violation {w.violation:.1e}")
    assert w.converged, w.note
    assert w.violation < 1e-6
    return w


def check(w):
    xs, X, Y = reference.grid()
    U = np.asarray(w["u"](X, Y))
    V = np.asarray(w["v"](X, Y))

    norm = reference.norm_l2(U, V, xs)
    print(f"L2 norm by trapezoid rule:  {norm:.6f}")
    assert abs(norm - 1.0) < 1e-4

    e = reference.gp_energy(U, V, xs, G, OMEGA)
    gap = abs(e - float(w.objective))
    print(f"GP energy by trapezoid rule: {e:.4f} vs objective "
          f"{float(w.objective):.4f} (gap {gap:.1e})")
    assert gap < 2e-2          # finite differences vs spectral, fine grid

    cores = reference.find_cores(U, V, xs)
    print(f"{len(cores)} vortex cores, windings:")
    for cx, cy, rho in cores:
        wind = reference.winding(w["u"], w["v"], cx, cy)
        print(f"  ({cx:+.2f}, {cy:+.2f}): |psi|^2 = {rho:.1e}, "
              f"winding = {wind:+.4f}")
        assert abs(wind - 1.0) < 1e-3       # quantised, and all the same sign
    assert len(cores) >= 6                  # the lattice, not a lone vortex
    return U, V, cores


def draw(w, U, V, cores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs, X, Y = reference.grid()
    L = reference.L
    d = xs[1] - xs[0]
    rho = U**2 + V**2
    phase = np.arctan2(V, U)
    dUx, dUy = np.gradient(U, d, d)
    dVx, dVy = np.gradient(V, d, d)
    Jx, Jy = U * dVx - V * dUx, U * dVy - V * dUy
    th = np.linspace(0, 2 * np.pi, 65)

    fig = plt.figure(figsize=(14.2, 4.8), dpi=130)
    fig.patch.set_facecolor("#0d0f14")
    fig.suptitle('a rotating condensate:  "bec = @[u, v] int[x, y] '
                 '(|grad psi|^2 / 2 + trap + g |psi|^4 / 2 - omega psi* Lz psi)'
                 '  st  int |psi|^2 = 1"', color="0.85", fontsize=10)

    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax1.set_facecolor("#0d0f14")
    s = 2
    ax1.plot_surface(X[::s, ::s], Y[::s, ::s], rho[::s, ::s], cmap="inferno",
                     rstride=1, cstride=1, lw=0, antialiased=True, alpha=0.96)
    ax1.set_zlim(0, float(rho.max()) * 1.1)
    ax1.set_axis_off()
    ax1.view_init(elev=42, azim=-55)
    ax1.set_box_aspect((1, 1, 0.52), zoom=1.3)
    ax1.set_title("condensate density $|\\psi|^2$\n(each vortex core punches "
                  "to zero)", color="white", fontsize=10, pad=2)

    ax2 = fig.add_subplot(1, 3, 2)
    ax2.set_facecolor("#0d0f14")
    ax2.imshow(rho.T, origin="lower", extent=[-L, L, -L, L], cmap="inferno")
    ax2.streamplot(xs, xs, Jx.T, Jy.T, color="#7dd3fc", density=1.3,
                   linewidth=0.8, arrowsize=0.9)
    for cx, cy, _ in cores:
        ax2.scatter(cx, cy, s=36, facecolors="none", edgecolors="white",
                    linewidths=1.3, zorder=5)
    ax2.set_title("superfluid current $\\mathrm{Im}(\\psi^* \\nabla \\psi)$\n"
                  f"{len(cores)} vortices, winding $+1$ each (checked)",
                  color="white", fontsize=10, pad=6)

    ax3 = fig.add_subplot(1, 3, 3)
    ax3.set_facecolor("#0d0f14")
    im = ax3.imshow(phase.T, origin="lower", extent=[-L, L, -L, L],
                    cmap="twilight", vmin=-np.pi, vmax=np.pi)
    for cx, cy, _ in cores:
        ax3.plot(cx + 0.25 * np.cos(th), cy + 0.25 * np.sin(th), color="white",
                 lw=1.0, ls="--", alpha=0.9)
    cb = plt.colorbar(im, ax=ax3, fraction=0.046, pad=0.04,
                      ticks=[-np.pi, 0, np.pi])
    cb.ax.set_yticklabels(["$-\\pi$", "$0$", "$\\pi$"], color="0.85", fontsize=9)
    ax3.set_title("phase $\\arg(\\psi)$: a $2\\pi$ pinwheel\naround every core",
                  color="white", fontsize=10, pad=6)

    for ax in (ax2, ax3):
        ax.set_xlim(-L, L); ax.set_ylim(-L, L); ax.set_aspect("equal")
        ax.tick_params(colors="0.75", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("0.3")
    fig.savefig(here / "bec.png", facecolor=fig.get_facecolor(),
                bbox_inches="tight")
    print("wrote bec.png")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--no-plot", action="store_true")
    o = a.parse_args()
    u0, v0 = setup()
    w = solve(u0, v0)
    U, V, cores = check(w)
    if not o.no_plot:
        draw(w, U, V, cores)
