"""Solve the quantum states of a neutron bouncing on a mirror under
gravity, check the eigenvalues against the Airy zeros to ten digits, turn
them into micrometres and pico-electronvolts, and draw the states at their
true scale (qbounce.png).

    python examples/files/qbounce/run.py          # ~15 s; writes qbounce.png
    python examples/files/qbounce/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
ZM = 14.0


def solve():
    p = sel.load(here / "qbounce.sel")
    wits = []
    for name, var in (("n1", "a1"), ("n2", "a2"), ("n3", "a3")):
        t0 = time.time()
        w = p.run(name)
        assert w.converged and w.violation < 1e-8, f"{name}: {w.note}"
        wits.append((var, w))
        print(f"{name}: E = {w.objective:.10f}   ({time.time() - t0:.1f} s)")
    return p, wits


def check(wits):
    eigs = np.array([float(w.objective) for _, w in wits])
    err = np.abs(eigs - reference.EIGS_EXACT)
    print(f"Airy zeros / 2^(1/3): {reference.EIGS_EXACT}")
    print(f"max |E - exact| = {err.max():.1e}")
    assert err.max() < 2e-9, err

    heights = reference.turning_heights_um(eigs)
    pevs = reference.energies_pev(eigs)
    assert 7.39 < reference.L_UM < 7.40          # the unit of z, micrometres
    for n, (h, e) in enumerate(zip(heights, pevs), 1):
        print(f"n = {n}:  turning height {h:.1f} um,  E = {e:.2f} peV")
    return eigs, heights, pevs


def draw(wits, eigs, heights):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#2a6f97", "#e07a1f", "#2a9d8f"]
    fig, ax = plt.subplots(figsize=(6.8, 5.6), dpi=160)

    zs = np.linspace(0.0, ZM, 1201)
    zum = zs * reference.L_UM
    # dashed: the classical turning height, z = E / (m g)
    lo, hi = 8.0, 46.0
    ax.plot([lo, hi], [lo, hi], ls="--", color="0.7", lw=1.2)
    ax.annotate("dashed: classical\nturning height", (36.5, 26.0),
                fontsize=9, color="0.45", ha="left")

    for k, ((var, w), col) in enumerate(zip(wits, colors)):
        u = zs * (ZM - zs) / 49.0 * np.asarray(w[var](zs))
        if u[np.argmax(np.abs(u))] < 0:
            u = -u
        x0 = heights[k]
        ax.plot(x0 + 3.6 * u, zum, color=col, lw=2.0)
        ax.axvline(x0, color=col, lw=0.7, alpha=0.25)
        ax.annotate(f"n = {k + 1}\n{heights[k]:.1f} $\\mu$m",
                    (x0 + 0.8, 52.5), fontsize=10, color=col)

    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 62)
    ax.set_xlabel("energy, as the classical turning height  $E/mg$  ($\\mu$m)")
    ax.set_ylabel("height above the mirror  ($\\mu$m)")
    ax.set_title("A neutron on a mirror: gravity's quantum states\n"
                 "$E_n$ = Airy zeros / $2^{1/3}$ to ten digits; "
                 f"ground state {reference.energies_pev(eigs)[0]:.2f} peV")
    fig.tight_layout()
    fig.savefig(here / "qbounce.png", bbox_inches="tight")
    print(f"wrote {here / 'qbounce.png'}")


if __name__ == "__main__":
    p, wits = solve()
    eigs, heights, pevs = check(wits)
    if "--no-plot" not in sys.argv:
        draw(wits, eigs, heights)
