"""A rotating Bose-Einstein condensate: bec.sel minimises the rotating-frame
Gross-Pitaevskii energy over a complex order parameter. The seed places the
eight vortices (one central, a ring of seven) and the solve relaxes them to
the energy minimum; a different seed can converge to a different count (F46).
The checks re-measure everything independently: the L2 norm and the energy by
trapezoid rule, and the topological winding of the phase around every core.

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
DEG = 33                                   # cheb(34, 34)
RING = [(0.0, 0.0)] + [(2.3 * np.cos(2 * np.pi * k / 7),
                        2.3 * np.sin(2 * np.pi * k / 7)) for k in range(7)]


def setup():
    # a vortex-imprinted seed: a broad cloud carrying one central core
    # and a ring of seven, each with a 2 pi phase winding. The energy
    # decides what survives; a structureless seed leaves lbfgs in a
    # shallow basin it cannot leave
    def psi(x, y):
        amp = 0.32 * np.exp(-(x**2 + y**2) / 9.0)
        ph = np.zeros_like(x)
        for cx, cy in RING:
            ph = ph + np.arctan2(y - cy, x - cx)
            amp = amp * np.tanh(2.0 * np.sqrt((x - cx)**2 + (y - cy)**2))
        return amp, ph

    u0 = reference.cheb_coeffs(lambda x, y: psi(x, y)[0] * np.cos(psi(x, y)[1]), DEG)
    v0 = reference.cheb_coeffs(lambda x, y: psi(x, y)[0] * np.sin(psi(x, y)[1]), DEG)
    return u0, v0


def solve(u0, v0):
    p = sel.load(here / "bec.sel", data={"omega": OMEGA, "g": G})
    t0 = time.time()
    w = p.run("bec", start={"u": u0, "v": v0})
    # lbfgs stalls at line-search limits on this landscape; a restart
    # from the stalled iterate clears the stale curvature memory, and
    # the third restart reaches a true stationary point
    for k in range(4):
        if w.converged:
            break
        uc = np.asarray(w.values["u"].coefficients)
        vc = np.asarray(w.values["v"].coefficients)
        w = p.run("bec", start={"u": uc, "v": vc})
        print(f"  restart {k}: objective {float(w.objective):.5f}, "
              f"converged={w.converged} ({time.time() - t0:.0f} s)")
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

    edge = reference.boundary_ratio(U, V)
    print(f"density at the walls / peak:  {edge:.1e}")
    assert edge < 1e-3                      # the box holds the whole cloud

    cores = reference.find_cores(U, V, xs)
    print(f"{len(cores)} vortex cores, windings:")
    for cx, cy, rho in cores:
        wind = reference.winding(w["u"], w["v"], cx, cy)
        print(f"  ({cx:+.2f}, {cy:+.2f}): |psi|^2 = {rho:.1e}, "
              f"winding = {wind:+.4f}")
        assert abs(wind - 1.0) < 1e-3       # quantised, and all the same sign
    # the true omega = 0.88 state: one core at the centre, seven in a ring
    assert len(cores) == 8
    r = sorted(np.hypot(cx, cy) for cx, cy, _ in cores)
    assert r[0] < 0.8 and all(1.4 < q < 3.6 for q in r[1:])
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
