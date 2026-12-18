"""Solve the three variational classics -- the hanging chain, Fermat's ray
over a road, the brachistochrone -- a few seconds each, and check each
curve against its closed form (reference.py): the catenary's a cosh, the
Snell invariant of the graded index, and the cycloid, on the branch that
dips below its destination. Draw all three against those closed forms.

    python examples/files/curves/run.py              # writes curves.png
    python examples/files/curves/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
SLACK, BEND, H, DEPTH, Y0 = 1.2, 5.0, 0.3, 0.3, 0.02
XS = np.linspace(0.0, 1.0, 401)


def curve(w, base):
    v = w["v"]
    return base + XS * (1 - XS) * np.array([float(v(x)) for x in XS])


# ---------------------------------------------------------------- solve

def solve():
    t0 = time.time()
    pc = sel.Program((here / "catenary.sel").read_text())
    pf = sel.Program((here / "fermat.sel").read_text())
    pb = sel.Program((here / "brachistochrone.sel").read_text())
    # the programs carry the constants now; the references must see the same
    assert float(pc.eval("slack")) == SLACK
    assert (float(pf.eval("bend")), float(pf.eval("h0")), float(pf.eval("h1"))) == (BEND, H, H)
    assert float(pb.eval("depth")) == DEPTH
    wc = pc.run("energy")
    wf = pf.run("ray")
    wb = pb.run("time")
    for w in (wc, wf, wb):
        print(w)
    print(f"[{time.time() - t0:.1f} s for all three]")
    y_cat = curve(wc, 0.0)
    y_ray = curve(wf, H)
    y_bra = curve(wb, Y0 * (1 - XS) + DEPTH * XS)
    return wc, wf, wb, y_cat, y_ray, y_bra


# ---------------------------------------------------------------- check

def check(wc, wf, wb, y_cat, y_ray, y_bra):
    # the chain is the catenary through the pins, at the asked length
    assert wc.converged and wc.violation < 1e-6
    d_cat = np.abs(y_cat - reference.catenary_y(SLACK, XS)).max()
    assert d_cat < 1e-6, d_cat
    _, _, _, energy = reference.catenary(SLACK)
    assert abs(wc.objective - energy) < 1e-6

    # the ray rides the road where the index says to, and is a true ray
    # (constant Snell invariant) on its free arcs. The for-all-x bound is
    # collocated: between nodes the polynomial may dip ~1e-3 below the
    # road, and refining disc/quad shrinks it -- that is refine's job
    assert wf.converged
    pinned = np.mean(np.abs(y_ray) < 1e-3)
    assert pinned > 0.15, pinned
    assert y_ray.min() > -1e-2
    spread = reference.snell_spread(XS, y_ray, BEND)
    assert spread < 2e-2, spread

    # the bead's path is the cycloid -- the branch that overshoots its
    # destination, since depth / width < 2 / pi -- and so is its time
    assert wb.converged
    T, _, _ = reference.cycloid(Y0, DEPTH)
    assert abs(wb.objective - T) / T < 1e-3, (wb.objective, T)
    d_bra = np.abs(y_bra - reference.cycloid_y(Y0, DEPTH, XS)).max()
    assert d_bra < 5e-3, d_bra
    assert y_bra.max() > DEPTH            # it really does dip below the end

    print(f"catenary max|dy| {d_cat:.1e}; ray {100 * pinned:.0f}% pinned, "
          f"Snell spread {spread:.1e}; cycloid time to {abs(wb.objective - T) / T:.1e} rel, "
          f"shape to {d_bra:.1e}")


# ---------------------------------------------------------------- draw

def draw(y_cat, y_ray, y_bra, wb):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=160)

    ax = axes[0]
    ax.plot(XS, reference.catenary_y(SLACK, XS), color="0.6", lw=3.5,
            label="a cosh((x-½)/a) + c")
    ax.plot(XS[::16], y_cat[::16], "o", color="#2a6f97", ms=4, label="sel argmin")
    ax.plot([0, 1], [0, 0], "k^", ms=8)
    ax.set_title(f"the chain, length {SLACK}\nagainst the catenary", fontsize=10)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    yy = np.linspace(-0.02, 0.42, 100)
    ax.imshow(np.exp(BEND * yy[::-1, None]) * np.ones((1, 2)),
              extent=(0, 1, -0.02, 0.42), aspect="auto", cmap="YlOrBr",
              alpha=0.35, vmin=1.0, vmax=np.exp(BEND * 0.42))
    ax.axhspan(-0.02, 0, color="0.3")
    ax.plot(XS, y_ray, color="#2a6f97", lw=2, label=f"sel ray, bend {BEND:g}")
    ax.plot([0, 1], [H, H], "k^", ms=8)
    ax.set_ylim(-0.02, 0.42)
    ax.set_title("the ray, pinned to the road\nfree arcs obey Snell", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper center")

    ax = axes[2]
    ax.plot(XS, reference.cycloid_y(Y0, DEPTH, XS), color="0.6", lw=3.5,
            label="cycloid, through the bottom")
    ax.plot(XS[::16], y_bra[::16], "o", color="#2a6f97", ms=4, label="sel argmin")
    ax.plot(1, DEPTH, "k^", ms=8)
    ax.axhline(DEPTH, color="0.8", lw=0.8, ls=":")
    ax.invert_yaxis()
    ax.set_title(f"the bead, {wb.objective:.4f} s to (1, {DEPTH})\n"
                 "below its destination and back up", fontsize=10)
    ax.legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("three classic curves, each one argmin, each checked against its closed form",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(here / "curves.png")
    print(f"wrote {here / 'curves.png'}")


if __name__ == "__main__":
    wc, wf, wb, y_cat, y_ray, y_bra = solve()
    check(wc, wf, wb, y_cat, y_ray, y_bra)
    if "--no-plot" not in sys.argv:
        draw(y_cat, y_ray, y_bra, wb)
