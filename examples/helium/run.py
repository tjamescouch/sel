"""Solve helium in perimetric coordinates, check the yardstick (-Z^2
with the repulsion off), the Pekeris energy, the measured ionization
energy -- and pin the witness's honest refusal to certify 216 degrees
of freedom as spectroscopy-grade. Draws helium.png.

    python examples/helium/run.py          # ~4 min; writes helium.png
    python examples/helium/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
AL = 1.7


def solve():
    p = sel.load(here / "helium.sel")
    out = {}
    for name in ("noee", "atom"):
        t0 = time.time()
        w = p.run(name)
        assert w.converged and w.violation < 1e-8, f"{name}: {w.note}"
        out[name] = w
        print(f"{name}: E = {w.objective:.8f}   ({time.time() - t0:.0f} s)")
    return p, out


def psi_callable(w):
    v = w["v"]

    def psi(x, y, z):
        return np.exp(-AL * (x + y + 2.0 * z) / 2.0) * np.asarray(v(x, y, z))

    return psi


def check(out):
    e_noee = float(out["noee"].objective)
    e_atom = float(out["atom"].objective)
    # the yardstick: repulsion off is two hydrogenic electrons, -Z^2
    assert abs(e_noee + 4.0) < 1e-6, e_noee
    # the atom against Pekeris
    assert abs(e_atom - reference.E_PEKERIS) < 5e-6, e_atom
    # the experiment: first ionization energy
    chi = reference.ionization_ev(e_atom)
    assert abs(chi - reference.ION_EV_MEASURED) < 1e-3, chi
    print(f"E(atom) = {e_atom:.7f}  (Pekeris {reference.E_PEKERIS}, "
          f"diff {e_atom - reference.E_PEKERIS:+.1e})")
    print(f"ionization: {chi:.5f} eV  (measured {reference.ION_EV_MEASURED}; "
          "the remainder is mass polarization + relativity + QED)")

    # the honest refusal: 216 degrees of freedom is not spectroscopy-
    # grade resolution, and the witness says so by name
    w = out["atom"]
    assert w.certified is False
    assert any("unresolved basis" in c for c in w.caveats), w.caveats
    print(f"witness: converged, NOT certified -- {'; '.join(w.caveats)}")

    # moments and symmetry from the pair density
    psi = psi_callable(w)
    r, D = reference.pair_density(psi)
    norm, r_mean = reference.radial_moments(r, D)
    assert abs(r_mean - reference.R_MEAN_PEKERIS) / reference.R_MEAN_PEKERIS < 0.01
    asym = float(np.max(np.abs(D - D.T)) / np.max(D))
    assert asym < 1e-3, asym      # exchange symmetry emerges, unimposed
    print(f"<r> = {r_mean:.4f} a0  (Pekeris ~{reference.R_MEAN_PEKERIS}); "
          f"exchange asymmetry {asym:.1e}")
    return r, D


def draw(out, r, D):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    w = out["atom"]
    psi = psi_callable(w)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=160)

    P = np.trapezoid(D, r, axis=1)
    P /= np.trapezoid(P, r)
    ax.plot(r, P, lw=1.8, color="#2a6f97", label="helium (solved)")
    for zeff, lab, colr in ((2.0, "hydrogenic Z = 2", "0.65"),
                            (27.0 / 16.0, "screened Z = 27/16", "0.4")):
        Ph = r ** 2 * np.exp(-2.0 * zeff * r)
        Ph /= np.trapezoid(Ph, r)
        ax.plot(r, Ph, lw=1.0, ls="--", color=colr, label=lab)
    ax.set_xlabel("$r_1$  (Bohr radii)")
    ax.set_ylabel("radial density  $P(r_1)$")
    ax.set_title("One electron's density sits between bare and screened\n"
                 f"$\\langle r \\rangle$ = {np.trapezoid(r * P, r):.4f} $a_0$",
                 fontsize=10)
    ax.legend(fontsize=8.5)

    im = bx.contourf(r, r, D.T / np.max(D), levels=24, cmap="magma")
    fig.colorbar(im, ax=bx, shrink=0.9)
    bx.set_aspect("equal")
    bx.set_xlabel("$r_1$  (Bohr radii)")
    bx.set_ylabel("$r_2$")
    bx.set_title("Pair density $D(r_1, r_2)$: exchange-symmetric,\n"
                 "no symmetry imposed anywhere", fontsize=10)
    fig.suptitle("Helium in perimetric coordinates: "
                 f"E = {float(w.objective):.6f} vs Pekeris {reference.E_PEKERIS}",
                 y=1.0)
    fig.tight_layout()
    fig.savefig(here / "helium.png", bbox_inches="tight")
    print(f"wrote {here / 'helium.png'}")


if __name__ == "__main__":
    p, out = solve()
    r, D = check(out)
    if "--no-plot" not in sys.argv:
        draw(out, r, D)
