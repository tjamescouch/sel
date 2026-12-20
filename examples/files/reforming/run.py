"""Solve the steam reforming equilibrium over temperature at two pressures,
check every composition against the equilibrium-constant route, and draw it
(reforming.png).

    python examples/files/reforming/run.py          # writes reforming.png
    python examples/files/reforming/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
TS = np.arange(700.0, 1301.0, 50.0)
PS = (1.0, 20.0)


def solve(Ts=TS, Ps=PS):
    p = sel.load(here / "reforming.sel")
    t0 = time.time()
    s = p.sweep("eq", T=[float(t) for t in Ts], P=[float(q) for q in Ps])
    print(f"{s}   ({time.time() - t0:.1f} s)")
    assert all(w.converged for w in s.witnesses.flat)
    return p, s


def check(p, s):
    low, high = np.asarray(p.eval("low")), np.asarray(p.eval("high"))
    Ts, Ps = s.axes["T"], s.axes["P"]
    n = s["n"]
    ref = np.array([[reference.composition(low, high, T, P) for P in Ps] for T in Ts])
    err = np.abs(n - ref).max()
    print(f"largest difference from the equilibrium-constant route: {err:.1e} mol")
    assert err < 5e-5, err

    atoms = np.asarray(p.eval("A")) @ n[..., None]
    lost = np.abs(atoms[..., 0] - np.asarray(p.eval("b"))).max()
    print(f"largest error in the atom balance: {lost:.1e} mol")
    assert lost < 1e-6, lost

    # Le Chatelier: heat drives the reforming on, pressure holds it back
    ch4 = n[..., 0]
    assert (np.diff(ch4, axis=0) < 0).all()
    if len(Ps) > 1:
        assert (np.diff(ch4, axis=1) > 0).all()
    for j, P in enumerate(Ps):
        i = int(np.argmin(np.abs(np.asarray(Ts) - 1000)))
        print(f"{Ts[i]:.0f} K, {P:.0f} atm: " + ", ".join(
            f"{k} {v:.4f}" for k, v in zip(reference.SPECIES, n[i, j])))
    return n, err


def draw(p, s, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    low, high = np.asarray(p.eval("low")), np.asarray(p.eval("high"))
    colors = ("#6b6b6b", "#2a6f97", "#c8553d", "#e0a11f", "#2a9d8f")
    names = ("CH$_4$", "H$_2$O", "CO", "CO$_2$", "H$_2$")
    fine = np.linspace(TS[0], TS[-1], 121)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.6), dpi=160, sharey=True)
    for j, (ax, P) in enumerate(zip(axes, PS)):
        ref = np.array([reference.composition(low, high, T, P) for T in fine])
        for i, (c, name) in enumerate(zip(colors, names)):
            ax.plot(fine, ref[:, i], color=c, lw=1.6)
            ax.plot(TS, n[:, j, i], "o", color=c, ms=4.5)
            ax.annotate(name, (fine[-1] + 12, ref[-1, i]), color=c, va="center")
        ax.set(xlim=(690, 1385), ylim=(-0.08, 3.6), xlabel="temperature (K)",
               title=f"{P:.0f} atm")
        ax.set_xticks(range(700, 1301, 100))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("moles at equilibrium, from 1 CH$_4$ + 3 H$_2$O")
    fig.suptitle("Steam reforming: dots minimise Gibbs energy in SEL, "
                 "lines use equilibrium constants")
    fig.tight_layout()
    fig.savefig(here / "reforming.png", bbox_inches="tight")
    print(f"wrote {here / 'reforming.png'}")


if __name__ == "__main__":
    p, s = solve()
    n, _ = check(p, s)
    if "--no-plot" not in sys.argv:
        draw(p, s, n)
