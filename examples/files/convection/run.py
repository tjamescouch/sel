"""When a layer heated from below starts to move, and how much heat it then carries.

    python examples/files/convection/run.py          # about three minutes; writes convection.png
"""
import pathlib
import sys

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
BOUNDARIES = {"rigid": "two solid plates", "half": "one solid, one free", "free": "two free surfaces"}
NEAR = np.array([-0.02, -0.01, 0.0, 0.01, 0.02])        # around each critical wavenumber
CURVE = np.linspace(1.4, 5.4, 9)
RAYLEIGH = (2000, 3000, 5000, 10000)
AMPLITUDES = (200.0, 100.0, 50.0, 400.0)                 # of the starting roll, tried in turn


def put(src, old, new):
    assert src.count(old) == 1, old
    return src.replace(old, new)


def setup():
    return {"onset": (here / "onset.sel").read_text(), "rolls": (here / "rolls.sel").read_text()}


def threshold(src, kind, a):
    """The Rayleigh number at which wavenumber a first grows: the most a
    disturbance of unit dissipation can gain from buoyancy is 1 / sqrt(Ra)."""
    w = sel.Program(put(src, "a = 3.0", f"a = {float(a)!r}")).run(kind)
    assert w.converged, w
    return 1 / float(w.objective) ** 2


def roll(src, ra, start=None, amplitudes=AMPLITUDES):
    """One steady roll at Rayleigh number ra. No flow at all solves the same
    equations exactly, at every Ra, and Newton can land on it: which start
    does differs between JAX versions. So an answer is only accepted if it
    carries heat. The neighbouring roll is tried first, then the program's
    own guess at each of several sizes."""
    tries = ([dict(start=start)] if start else []) + [dict(amplitude=a) for a in amplitudes]
    nu = float("nan")
    for t in tries:
        text = put(src, "Ra = 2000.0", f"Ra = {float(ra)!r}")
        if "amplitude" in t:
            text = put(text, "0 - 200.0 (m = 1)", f"0 - {float(t['amplitude'])!r} (m = 1)")
        p = sel.Program(text)
        w = p.run("roll", start=t["start"]) if "start" in t else p.run("roll")
        nu = float(p.eval("nusselt"))
        if w.converged and nu > 1.01:
            return dict(ra=ra, nu=nu, residual=float(w.objective), w=w,
                        A=np.asarray(p["A"]), B=np.asarray(p["B"]),
                        start={v: np.asarray(w[v]) for v in "XY"})
    raise AssertionError(f"Ra = {ra}: every start fell into the no-flow state (Nu = {nu:.4f})")


def solve(src, rayleigh=RAYLEIGH, curve=CURVE):
    near = {k: [threshold(src["onset"], k, reference.CRITICAL[k][1] + d) for d in NEAR] for k in BOUNDARIES}
    wide = {k: [threshold(src["onset"], k, float(a)) for a in curve] for k in BOUNDARIES}
    rolls, start = [], None
    for ra in rayleigh:                                  # upwards, each from the one before
        rolls.append(roll(src["rolls"], ra, start))
        start = rolls[-1]["start"]
    return dict(near=near, wide=wide, curve=np.asarray(curve), rolls=rolls)


def critical(near, kind):
    """The minimum of Ra over wavenumber, from a parabola through five solves."""
    c = np.polyfit(NEAR, near, 2)
    d = -c[1] / (2 * c[0])
    return reference.CRITICAL[kind][1] + d, float(np.polyval(c, d))


def check(out):
    found = {}
    for kind in BOUNDARIES:
        a, ra = critical(out["near"][kind], kind)
        ra_ref, a_ref = reference.CRITICAL[kind]
        assert abs(ra - ra_ref) < 2e-3 and abs(a - a_ref) < 2e-3, (kind, a, ra)
        # the whole curve against the collocation solve, a different method
        mine = np.asarray(out["wide"][kind])
        theirs = np.array([reference.onset(float(x), kind) for x in out["curve"]])
        assert np.abs(mine / theirs - 1).max() < 1e-6, (kind, np.abs(mine / theirs - 1).max())
        found[kind] = (a, ra)
    assert np.abs(np.asarray(out["wide"]["free"]) / reference.free_free(out["curve"]) - 1).max() < 1e-6
    for r in out["rolls"]:
        carried = reference.flux(r["A"], r["B"], reference.K)
        assert abs(r["nu"] - carried) < 2e-4, (r["ra"], r["nu"], carried)   # true of a real flow only
        assert abs(r["nu"] / reference.NUSSELT[r["ra"]][0] - 1) < 1e-4, (r["ra"], r["nu"])
        r["carried"] = carried
    return found


def draw(out, found):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"rigid": "#4da3ff", "half": "#7ddc8a", "free": "#ff8a3d"}
    with plt.style.context("dark_background"):
        fig, ((ax, bx), (cx, dx)) = plt.subplots(2, 2, figsize=(12.4, 8.2), dpi=150)
        fine = np.linspace(out["curve"][0], out["curve"][-1], 120)
        for kind, name in BOUNDARIES.items():
            ax.plot(fine, [reference.onset(float(a), kind) for a in fine], color=colours[kind], lw=1.2)
            ax.plot(out["curve"], out["wide"][kind], "o", color=colours[kind], ms=5, label=name)
            a, ra = found[kind]
            ax.plot([a], [ra], "*", color="white", ms=11, zorder=3)
            ax.annotate(f"{ra:.1f}", (a, ra), textcoords="offset points", xytext=(8, -14), fontsize=9)
        ax.set_ylim(0, 4000), ax.set_xlabel("wavenumber of the disturbance"), ax.set_ylabel("Rayleigh number")
        ax.legend(frameon=False, loc="upper center")
        ax.set_title("Above its curve the layer moves (dots: sel; lines: collocation)", fontsize=10)

        ras = [r["ra"] for r in out["rolls"]]
        bx.plot([0, found["rigid"][1]] + ras, [1, 1] + [r["nu"] for r in out["rolls"]], "-o",
                color="#4da3ff", label="this solve")
        bx.plot(list(reference.NUSSELT), [v[1] for v in reference.NUSSELT.values()], "D", color="#ffcf4d",
                ms=7, mfc="none", label="Clever and Busse 1974")
        bx.set_xlabel("Rayleigh number"), bx.set_ylabel("Nusselt number (heat carried / conduction)")
        bx.legend(frameon=False, loc="upper left")
        bx.set_title("Still below 1707.8, then the rolls carry the heat", fontsize=10)

        x, z = np.linspace(0, 2 * np.pi / reference.K, 161), np.linspace(0, 1, 81)
        for axis, r in ((cx, out["rolls"][0]), (dx, out["rolls"][-1])):
            psi, temp = reference.fields(r["A"], r["B"], reference.K, x, z)
            axis.imshow(temp, origin="lower", extent=(x[0], x[-1], 0, 1), cmap="inferno", vmin=0, vmax=1,
                        aspect="auto", interpolation="bilinear")
            axis.contour(x, z, psi, 9, colors="white", linewidths=0.7)
            axis.set_xlabel("x"), axis.set_ylabel("z")
            axis.set_title(f"Temperature and streamlines, Ra = {r['ra']:,}: Nu = {r['nu']:.4f}", fontsize=10)
        fig.tight_layout()
        fig.savefig(here / "convection.png")
    print(f"wrote {here / 'convection.png'}")


def main():
    out = solve(setup())
    found = check(out)
    for kind, name in BOUNDARIES.items():
        a, ra = found[kind]
        print(f"{name:20s} critical wavenumber {a:.4f}  Ra {ra:.4f}  (textbook {reference.CRITICAL[kind][0]:.4f})")
    for r in out["rolls"]:
        print(f"Ra {r['ra']:6d}  Nu {r['nu']:.4f}  1 + <w th> {r['carried']:.4f}  published "
              f"{reference.NUSSELT[r['ra']][0]}  residual {r['residual']:.1e}")
    if "--no-plot" not in sys.argv:
        draw(out, found)


if __name__ == "__main__":
    main()
