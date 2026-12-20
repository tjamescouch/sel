"""Solve the shells of hydrogen (1s..4f) and the same shells around a
screened nucleus, check the Coulomb degeneracy against the closed form
and every screened level against an independent finite-difference
eigensolver, and draw the level diagram with the 4s/3d inversion and
the orbital clouds (aufbau.png).

    python examples/files/aufbau/run.py          # ~2.5 min; writes aufbau.png
    python examples/files/aufbau/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
RM = 60.0

COULOMB = {"c1s": 1, "c2s": 2, "c2p": 2, "c3s": 3, "c3p": 3, "c3d": 3,
           "c4s": 4, "c4f": 4}
SCREENED = ["z1s", "z2s", "z3s", "z4s", "z2p", "z3p", "z3d"]
ORDER = ["c1s", "c2s", "c3s", "c4s", "c2p", "c3p", "c3d", "c4f"] + SCREENED
L_OF = {"s": 0, "p": 1, "d": 2, "f": 3}


def solve():
    p = sel.load(here / "aufbau.sel")
    E, wits = {}, {}
    for name in ORDER:
        t0 = time.time()
        w = p.run(name)
        assert w.converged and w.violation < 1e-8, f"{name}: {w.note}"
        E[name], wits[name] = float(w.objective), w
        print(f"{name}: E = {w.objective:+.7f}   ({time.time() - t0:.0f} s)")
    return p, E, wits


def check(p, E):
    # z3d's r^3 envelope leaves the norm form with numerically null
    # directions. eigen minimises over the ones the norm misses to
    # rounding (dropping them wholesale used to raise E by 2e-4), so
    # the two routes now agree -- but the caveat still fires, and the
    # answer is uncertified: that boundary is what this pins.
    we = p.run("z3d", via="eigen disc x3: cheb(88) quad 150")
    assert any("null norm directions" in c for c in we.caveats)
    assert not we.certified
    gap = float(we.objective) - E["z3d"]
    assert abs(gap) < 1e-6, gap
    print(f"z3d: eigen agrees with the iterative route to {abs(gap):.1e} "
          "(null directions minimised over; caveat still named)")

    # Coulomb: every l at the same n on -1/(2 n^2)
    for name, n in COULOMB.items():
        tol = 5e-6 if n == 4 else 1e-7
        assert abs(E[name] - reference.coulomb(n)) < tol, (name, E[name])
    assert abs(E["c2s"] - E["c2p"]) < 1e-7              # the degeneracy itself
    assert max(E["c3s"], E["c3p"], E["c3d"]) - min(E["c3s"], E["c3p"], E["c3d"]) < 1e-7
    assert abs(E["c4s"] - E["c4f"]) < 5e-6

    # screened: every level against the Richardson-extrapolated FD solver
    fd_s = reference.fd_levels(0, 4)
    fd_p = reference.fd_levels(1, 2)
    fd_d = reference.fd_levels(2, 1)
    ref = {"z1s": fd_s[0], "z2s": fd_s[1], "z3s": fd_s[2], "z4s": fd_s[3],
           "z2p": fd_p[0], "z3p": fd_p[1], "z3d": fd_d[0]}
    for name, v in ref.items():
        err = abs(E[name] - v)
        print(f"{name}: sel {E[name]:+.6f}  fd {v:+.6f}  (diff {err:.1e})")
        assert err < 2e-4 * max(1.0, abs(v)), (name, E[name], v)

    # the story: screening splits the shell by penetration, and 4s
    # dives below 3d -- the aufbau inversion
    assert E["z3s"] < E["z3p"] < E["z3d"]
    assert E["z4s"] < E["z3d"]
    print(f"aufbau inversion: E(4s) = {E['z4s']:.5f} < E(3d) = {E['z3d']:.5f}"
          f"  (Coulomb keeps them {E['c4s']:.5f} > {E['c3d']:.5f})")
    return ref


def cloud(wits, state, var, l, half=26.0, n=321):
    """The orbital density in the (x, z) plane: (u/r)^2 |Y_l0|^2."""
    xs = np.linspace(-half, half, n)
    X, Z = np.meshgrid(xs, xs, indexing="ij")
    R = np.sqrt(X ** 2 + Z ** 2) + 1e-9
    rr = np.linspace(0.0, RM, 4001)
    env = {0: rr * (RM - rr) / (RM ** 2 / 4.0),
           1: rr ** 2 * (RM - rr) / ((2 * RM / 3) ** 2 * (RM / 3)),
           2: rr ** 3 * (RM - rr) / ((3 * RM / 4) ** 3 * (RM / 4)),
           3: rr ** 4 * (RM - rr) / ((4 * RM / 5) ** 4 * (RM / 5))}[l]
    u = env * np.asarray(wits[state][var](rr))
    Rfun = np.interp(R, rr[1:], u[1:] / rr[1:])
    dens = Rfun ** 2 * reference.y_l0_sq(l, Z / R)
    return xs, dens


def draw(E, wits):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    fig = plt.figure(figsize=(13.2, 5.4), dpi=160)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1, 1])
    ax = fig.add_subplot(gs[0])

    # levels in the window where the story happens; the deep screened
    # 1s/2s/2p are printed, not drawn
    def level(x0, x1, e, color, lw=2.2):
        ax.plot([x0, x1], [e, e], color=color, lw=lw)

    for name in ("c3s", "c3p", "c3d"):
        level(0.08, 0.42, E[name], "#4fb3f0")
    for name in ("c4s", "c4f"):
        level(0.08, 0.42, E[name], "#4fb3f0")
    ax.annotate("n = 3", (0.03, E["c3s"]), fontsize=10, color="#4fb3f0",
                ha="right", va="center")
    ax.annotate("n = 4", (0.03, E["c4s"] + 0.004), fontsize=10, color="#4fb3f0",
                ha="right", va="center")
    for name, lab in (("z3s", "3s"), ("z3p", "3p"), ("z3d", "3d"), ("z4s", "4s")):
        col = "#ff5a5f" if name in ("z4s", "z3d") else "#aaaaaa"
        level(0.58, 0.92, E[name], col)
        ax.annotate(lab, (0.94, E[name]), fontsize=10, color=col, va="center")
    ax.plot([0.42, 0.58], [E["c3d"], E["z3d"]], ls=":", color="0.4", lw=1.0)
    ax.plot([0.42, 0.58], [E["c4s"], E["z4s"]], ls=":", color="0.4", lw=1.0)
    ax.annotate("4s dives below 3d", (0.75, E["z4s"] - 0.028),
                fontsize=10, color="#ff5a5f", ha="center")
    ax.set_xlim(-0.12, 1.05)
    ax.set_ylim(-0.42, 0.01)
    ax.set_xticks([0.25, 0.75])
    ax.set_xticklabels(["bare Coulomb\n(every l degenerate)",
                        "screened nucleus\n(split by penetration)"])
    ax.set_ylabel("energy  (Hartree)")
    ax.set_title("The aufbau inversion\n"
                 f"E(4s) = {E['z4s']:.4f} < E(3d) = {E['z3d']:.4f}", fontsize=11)

    for k, (state, var, l, lab) in enumerate(
            [("c3d", "dd3", 2, "3d  (m = 0)"), ("c4f", "f4", 3, "4f  (m = 0)")]):
        axc = fig.add_subplot(gs[k + 1])
        xs, dens = cloud(wits, state, var, l)
        axc.contourf(xs, xs, dens.T, levels=24, cmap="magma")
        axc.set_aspect("equal")
        axc.set_title(lab + f"   E = {E[state]:.5f}", fontsize=10)
        axc.set_xlabel("x  (Bohr radii)")
        if k == 0:
            axc.set_ylabel("z")
    fig.suptitle("Shells as selections: one functional per (n, l), orthogonal to the states below",
                 y=1.0)
    fig.tight_layout()
    fig.savefig(here / "aufbau.png", bbox_inches="tight")
    print(f"wrote {here / 'aufbau.png'}")


if __name__ == "__main__":
    p, E, wits = solve()
    check(p, E)
    if "--no-plot" not in sys.argv:
        draw(E, wits)
