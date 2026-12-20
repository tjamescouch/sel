"""Solve two fans of geodesics -- the induced metric of a Gaussian bump and
the Poincare half-plane -- check the bump fan against scipy's solve_bvp on
the geodesic ODE and the hyperbolic fan against the closed forms (both in
reference.py), and draw both geometries.

    python examples/files/geodesic/run.py         # about 15 s; writes geodesic.png
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent

K, T = 24, 128
AMP, S = 0.55, 0.45
Kh = 9
TS = np.linspace(0, 1, T + 1)


def hfun(x, y):
    return AMP * np.exp(-(x ** 2 + y ** 2) / (2 * S ** 2))


def straight(PA, PB):
    return (1 - TS)[None, :, None] * PA[:, None] + TS[None, :, None] * PB[:, None]


# ---------------------------------------------------------------- setup

def setup():
    ys = np.linspace(-1.05, 1.05, K)
    PA = np.stack([-1.6 * np.ones(K), ys], 1)
    PB = np.stack([+1.6 * np.ones(K), ys], 1)
    HA = np.tile([[-2.0, 0.4]], (Kh, 1))
    HB = np.stack([np.linspace(-0.9, 2.3, Kh), np.linspace(0.35, 1.5, Kh)], 1)
    return PA, PB, HA, HB


# ---------------------------------------------------------------- solve

def solve(PA, PB, HA, HB):
    p = sel.load(here / "bump.sel")
    # the program carries the fan; the references must see the same one
    assert (float(p.eval("K")), float(p.eval("T"))) == (K, T)
    assert (float(p.eval("amp")), float(p.eval("s"))) == (AMP, S)
    assert np.allclose(np.asarray(p.eval("Pa")), PA)
    assert np.allclose(np.asarray(p.eval("Pb")), PB)
    t0 = time.time()
    w = p.run("geo", start={"p": straight(PA, PB)})
    print(w)
    print(f"[bump fan: {K} geodesics, {K * (T + 1) * 2} unknowns, "
          f"{time.time() - t0:.1f} s]")
    assert w.converged

    ph = sel.load(here / "halfplane.sel")
    assert np.allclose(np.asarray(ph.eval("Pa")), HA)
    assert np.allclose(np.asarray(ph.eval("Pb")), HB)
    wh = ph.run("geo", start={"p": straight(HA, HB)})
    assert wh.converged
    return np.asarray(w["p"]), np.asarray(wh["p"]), wh.objective


# ---------------------------------------------------------------- check

def check(path, hpath, E_h, PA, PB, HA, HB):
    # the bump fan satisfies the geodesic ODE, curve by curve
    ode = reference.bump_ode(AMP, S)
    errs = [reference.bvp_gap(ode, TS, path[k], PA[k], PB[k]) for k in range(K)]
    print(f"bump fan vs solve_bvp on the geodesic ODE: max |diff| = {max(errs):.2e}")
    assert max(errs) < 1e-3

    # each hyperbolic geodesic lies on its circle centred on the boundary...
    circ = []
    for k in range(Kh):
        c, r = reference.halfplane_circle(HA[k], HB[k])
        circ.append(np.abs(np.hypot(hpath[k, :, 0] - c, hpath[k, :, 1]) - r).max())
    # ...and the fan's total energy is the hyperbolic distances, squared / T
    E_exact = float((reference.halfplane_distance(HA, HB) ** 2).sum() / T)
    print(f"half-plane fan: max distance from the exact circles {max(circ):.2e}; "
          f"energy {E_h:.6f} vs closed form {E_exact:.6f}")
    assert max(circ) < 2e-3
    assert abs(E_h - E_exact) < 1e-3 * E_exact


# ----------------------------------------------------------------- draw

def draw(path, hpath, HA, HB):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    fig = plt.figure(figsize=(12.8, 5.2), dpi=160)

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
    ax.set_box_aspect((1, 1, 0.5), zoom=1.36)
    ax.set_title("parallel rays lensed by the metric of a hill\n"
                 "(every curve 3e-5 from scipy's geodesic-ODE solve)",
                 fontsize=10, color="0.7", y=0.99)

    ax2 = fig.add_subplot(1, 2, 2)
    th = np.linspace(0, np.pi, 300)
    for k in range(Kh):
        c, r = reference.halfplane_circle(HA[k], HB[k])
        ax2.plot(c + r * np.cos(th), r * np.sin(th), color="0.35", lw=0.9, zorder=1)
        ax2.plot(hpath[k, :, 0], hpath[k, :, 1],
                 color=plt.get_cmap("magma")(0.35 + 0.06 * k), lw=2.0, zorder=3)
    ax2.scatter(*HA[0], s=40, color="#4fb3f0", zorder=5)
    ax2.scatter(HB[:, 0], HB[:, 1], s=18, color="0.8", zorder=5)
    ax2.axhline(0, color="0.7", lw=1.2)
    ax2.set_xlim(-2.15, 3.4), ax2.set_ylim(-0.05, 2.45)
    ax2.set_aspect("equal")
    ax2.set_axis_off()
    ax2.set_title("the same program in the Poincare half-plane\n"
                  "(grey: the exact circles centred on the boundary)",
                  fontsize=10, color="0.7")

    fig.suptitle("geodesics as one selection:  argmin sum g_ab(x) v^a v^b  --  "
                 "the metric tensor is the program", y=0.99)
    fig.subplots_adjust(left=0.0, right=1.0, top=0.88, bottom=0.02, wspace=0.04)
    fig.savefig(here / "geodesic.png")
    print(f"wrote {here / 'geodesic.png'}")


if __name__ == "__main__":
    PA, PB, HA, HB = setup()
    path, hpath, E_h = solve(PA, PB, HA, HB)
    check(path, hpath, E_h, PA, PB, HA, HB)
    if "--no-plot" not in sys.argv:
        draw(path, hpath, HA, HB)
