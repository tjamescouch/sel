"""Solve helium in perimetric coordinates -- plus the repulsion-off
yardstick and the hydrogen negative ion from the same energy density --
check the Pekeris energy as a TRUE variational bound, the measured
ionization energy and electron affinity, and pin the witness's honest
refusal to certify 216 degrees of freedom. Draws helium.png.

    python examples/files/helium/run.py          # ~8 min; writes helium.png
    python examples/files/helium/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
AL = {"atom": 1.7, "noee": 1.7, "anion": 0.5}
VAR = {"atom": "v", "noee": "w", "anion": "va"}


def solve():
    p = sel.load(here / "helium.sel")
    out = {}
    for name in ("noee", "atom", "anion"):
        t0 = time.time()
        w = p.run(name)
        assert w.converged and w.violation < 1e-8, f"{name}: {w.note}"
        out[name] = w
        print(f"{name}: E = {w.objective:.8f}   ({time.time() - t0:.0f} s)")
    return p, out


def psi_callable(out, name):
    v = out[name][VAR[name]]
    alq = AL[name]

    def psi(x, y, z):
        return np.exp(-alq * (x + y + 2.0 * z) / 2.0) * np.asarray(v(x, y, z))

    return psi


def check(p, out):
    e_noee = float(out["noee"].objective)
    e_atom = float(out["atom"].objective)
    e_anion = float(out["anion"].objective)

    # the yardstick: repulsion off is two hydrogenic electrons, -Z^2
    assert abs(e_noee + 4.0) < 1e-6, e_noee
    # the atom against Pekeris -- ABOVE it, as a variational bound
    # must be (an L = 12 box dipped 1.1e-6 below, which no bound can)
    assert 0.0 < e_atom - reference.E_PEKERIS < 5e-6, e_atom
    chi = reference.ionization_ev(e_atom)
    assert abs(chi - reference.ION_EV_MEASURED) < 1e-3, chi
    print(f"E(atom) = {e_atom:.7f}  (Pekeris {reference.E_PEKERIS}, "
          f"+{e_atom - reference.E_PEKERIS:.1e} above: a true bound)")
    print(f"ionization: {chi:.5f} eV  (measured {reference.ION_EV_MEASURED}; "
          "the remainder is mass polarization + relativity + QED)")

    # the anion: bound through correlation alone, and the bound is
    # variational -- E sits between the exact value and -0.5
    assert reference.E_H_MINUS < e_anion < -0.5, e_anion
    ea = reference.affinity_ev(e_anion)
    assert abs(ea - reference.EA_EV_MEASURED) < 3e-3, ea
    print(f"E(H-) = {e_anion:.6f}  (exact {reference.E_H_MINUS}; "
          f"bound: below -0.5)  affinity {ea:.4f} eV "
          f"(measured {reference.EA_EV_MEASURED})")

    # an independent algorithm on the same discretization: via eigen
    # assembles the two quadratic forms and takes the lowest eigenpair
    # -- the global discrete optimum, no start, no iteration -- and it
    # must land where the iterative route landed
    we = p.run("atom", via="eigen disc v: cheb(6, 6, 6) quad 20")
    assert we.converged and abs(float(we.objective) - e_atom) < 1e-7
    assert any("null norm directions" in c for c in we.caveats)
    print(f"eigen route: E = {float(we.objective):.8f}  (agrees to "
          f"{abs(float(we.objective) - e_atom):.1e}; the witness also names "
          "the nearly degenerate basis directions)")

    # the honest refusal: 216 degrees of freedom is not spectroscopy-
    # grade resolution, and the witness says so by name
    w = out["atom"]
    assert w.certified is False
    assert any("unresolved basis" in c for c in w.caveats), w.caveats
    print(f"witness: converged, NOT certified -- {'; '.join(w.caveats)}")

    # moments and symmetry from the pair density
    psi = psi_callable(out, "atom")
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
    plt.style.use("dark_background")

    w = out["atom"]
    fig, (ax, bx, cx) = plt.subplots(1, 3, figsize=(15.6, 4.5), dpi=160)

    P = np.trapezoid(D, r, axis=1)
    P /= np.trapezoid(P, r)
    ax.plot(r, P, lw=1.8, color="#4fb3f0", label="helium (solved)")
    for zeff, lab, colr in ((2.0, "hydrogenic Z = 2", "0.5"),
                            (27.0 / 16.0, "screened Z = 27/16", "0.8")):
        Ph = r ** 2 * np.exp(-2.0 * zeff * r)
        Ph /= np.trapezoid(Ph, r)
        ax.plot(r, Ph, lw=1.0, ls="--", color=colr, label=lab)
    ax.set_xlabel("$r_1$  (Bohr radii)")
    ax.set_ylabel("radial density  $P(r_1)$")
    ax.set_title("One electron's density against\nbare and screened",
                 fontsize=10)
    ax.legend(fontsize=8.5)

    im = bx.contourf(r, r, D.T / np.max(D), levels=24, cmap="magma")
    fig.colorbar(im, ax=bx, shrink=0.9)
    bx.set_aspect("equal")
    bx.set_xlabel("$r_1$  (Bohr radii)")
    bx.set_ylabel("$r_2$")
    bx.set_title("Pair density $D(r_1, r_2)$: exchange-\nsymmetric, no symmetry imposed",
                 fontsize=10)

    psi_a = psi_callable(out, "anion")
    ra, Da = reference.pair_density(psi_a, n_r=120, r_max=12.0, n_u=32)
    Pa = np.trapezoid(Da, ra, axis=1)
    Pa /= np.trapezoid(Pa, ra)
    Ph = np.interp(ra, r, P, right=0.0)
    cx.plot(ra, Pa, lw=1.8, color="#ff5a5f", label="H$^-$ (solved)")
    cx.plot(ra, Ph, lw=1.2, color="#4fb3f0", label="helium, same scale")
    cx.set_xlabel("$r_1$  (Bohr radii)")
    cx.set_title("The anion's halo: bound only through\ncorrelation, "
                 f"E = {float(out['anion'].objective):.5f} < $-1/2$",
                 fontsize=10)
    cx.legend(fontsize=8.5)

    fig.suptitle("Helium in perimetric coordinates: "
                 f"E = {float(w.objective):.6f}, "
                 f"+{float(w.objective) - reference.E_PEKERIS:.1e} above "
                 f"Pekeris's {reference.E_PEKERIS} -- a true variational bound",
                 y=1.0)
    fig.tight_layout()
    fig.savefig(here / "helium.png", bbox_inches="tight")
    print(f"wrote {here / 'helium.png'}")


if __name__ == "__main__":
    p, out = solve()
    r, D = check(p, out)
    if "--no-plot" not in sys.argv:
        draw(out, r, D)
