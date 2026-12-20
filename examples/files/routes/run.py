"""Solve the four seeded routes, check the three stable ones against an
independent piecewise-linear descent (which never sees SEL's basis or
quadrature), measure the fourth class's instability honestly, and draw
the terrain with all four.

    python examples/files/routes/run.py            # about 30 s; writes routes.png
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
SRC = (here / "routes.sel").read_text()
XS = np.linspace(0.0, 1.0, 1201)

BASES = {"north": lambda x: 2.2 + 0 * x,
         "south": lambda x: -2.0 + 0 * x,
         "weave_nsn": lambda x: 2.6 * np.sin(3.0 * np.pi * x),
         "weave_sns": lambda x: -2.4 * np.sin(3.0 * np.pi * x)}
STABLE = ("north", "weave_sns", "south")


def lobes(ys):
    sgn = np.sign(ys[np.abs(ys) > 0.02])
    return 1 + int(np.sum(np.diff(sgn) != 0))


# ---------------------------------------------------------------- solve

def solve():
    p = sel.Program(SRC)
    rows = {}
    t0 = time.time()
    for name in ("north", "weave_nsn", "weave_sns", "south"):
        w = p.run(name)
        assert w.converged, name
        h = w.fn("h")
        ys = np.array([(BASES[name](x) + float(h(x))) * x * (1.0 - x)
                       for x in XS])
        rows[name] = dict(J=float(w.objective), ys=ys)
        print(f"{name:10s} J = {rows[name]['J']:.5f}  lobes = {lobes(ys)}")
    print(f"[{time.time() - t0:.1f} s for four solves]")
    return rows


# ---------------------------------------------------------------- check

def check(rows):
    for name in STABLE:
        r = rows[name]
        # SEL's objective is the fine-quadrature cost of its own path:
        # the number is about the path, not about the discretization
        Jf = reference.cost(XS, r["ys"])
        assert abs(r["J"] - Jf) < 1e-3, (name, r["J"], Jf)
        # descending the independent discretization from SEL's path goes
        # almost nowhere: the route is a genuine optimum, not an artifact
        xp, yp = reference.polish(XS, r["ys"])
        gain = Jf - reference.cost(xp, yp)
        assert gain < 6e-3, (name, gain)
        print(f"{name:10s} fine cost gap {abs(r['J'] - Jf):.1e}, "
              f"independent polish gains only {gain:.1e}")
    # the three stable routes are three distinct classes, in this order
    assert lobes(rows["north"]["ys"]) == 1
    assert lobes(rows["south"]["ys"]) == 1
    assert lobes(rows["weave_sns"]["ys"]) == 3
    assert rows["south"]["J"] < rows["north"]["J"] < rows["weave_sns"]["J"]
    assert rows["north"]["ys"].max() > 0 and rows["south"]["ys"].min() < 0
    # the N-S-N story, both sides (review F69): SEL's descent leaves the
    # class in the cheb(28) basis (two lobes, not three), but the class
    # itself HOLDS -- the reference's own descent from the N-S-N seed
    # keeps three lobes -- so the escape belongs to the basis, not the
    # class. SEL's escaped point is not a reference optimum either.
    nsn = rows["weave_nsn"]
    assert lobes(nsn["ys"]) == 2
    xr, yr = reference.best_route("weave_nsn")
    assert lobes(yr) == 3, lobes(yr)
    print(f"reference holds N-S-N: 3 lobes, cost {reference.cost(xr, yr):.3f}")
    xp, yp = reference.polish(XS, nsn["ys"])
    assert reference.cost(XS, nsn["ys"]) - reference.cost(xp, yp) > 0.1
    print("all checks passed")


# ---------------------------------------------------------------- draw

def draw(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    gx = np.linspace(0.0, 1.0, 320)
    gy = np.linspace(-0.6, 0.6, 240)
    GX, GY = np.meshgrid(gx, gy)
    VZ = reference.V(GX, GY)

    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    ax.imshow(VZ, extent=[0, 1, -0.6, 0.6], origin="lower", cmap="magma",
              aspect="auto", alpha=0.85)
    ax.contour(GX, GY, VZ, levels=[0.6, 1.2, 1.8, 2.4], colors="w",
               linewidths=0.5, alpha=0.4)
    labels = {"north": "north, over all three",
              "south": "south, under all three (best)",
              "weave_sns": "weave S-N-S",
              "weave_nsn": "the N-S-N seed, slid out of its class"}
    for name, color in (("north", "tab:cyan"), ("south", "gold"),
                        ("weave_sns", "tab:green"), ("weave_nsn", "tab:pink")):
        r = rows[name]
        ls = "--" if name == "weave_nsn" else "-"
        ax.plot(XS, r["ys"], color=color, lw=2.2, ls=ls,
                label=f"{labels[name]}: J = {r['J']:.3f}")
    ax.scatter([0, 1], [0, 0], s=90, color="w", edgecolor="k", zorder=5)
    ax.set_title("four seeds, three stable routes -- the terrain decides")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(here / "routes.png", dpi=150)
    print(f"wrote {here / 'routes.png'}")


if __name__ == "__main__":
    rows = solve()
    check(rows)
    if "--no-plot" not in sys.argv:
        draw(rows)
