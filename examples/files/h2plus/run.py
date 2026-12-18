"""Solve the hydrogen molecular ion: the bond length is an unknown of the
same selection as the wavefunction, so one solve returns the equilibrium
geometry with no scan.  Check against the exact Born-Oppenheimer benchmark,
sweep the clamped-proton energy curve, and read the vibration frequency off
its curvature (h2plus.png).

    python examples/files/h2plus/run.py          # ~3 min; writes h2plus.png
    python examples/files/h2plus/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent

CURVE_R = [1.0, 1.25, 1.5, 1.75, 1.9, 2.0, 2.1, 2.25, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0]
FIT_R = [1.9, 2.0, 2.1]      # the three points the curvature is read from


def solve():
    p = sel.load(here / "h2plus.sel")
    t0 = time.time()
    w = p.run("bond")
    assert w.converged and w.violation < 1e-8, w.note
    rb = float(np.asarray(w["Rb"]))
    print(f"bond: E = {w.objective:.6f}, R = {rb:.5f}   ({time.time() - t0:.1f} s)")
    return p, w, rb


def check_bond(w, rb):
    e = float(w.objective)
    assert abs(e - reference.E_MIN_EXACT) < 2e-5, e
    assert abs(rb - reference.R_E_EXACT) < 1e-3, rb
    print(f"exact Born-Oppenheimer: E = {reference.E_MIN_EXACT}, R = {reference.R_E_EXACT}")
    print(f"bond length  {reference.bond_angstrom(rb):.4f} A")
    print(f"well depth   {reference.binding_ev(e):.3f} eV  (D_e; spectroscopy: 2.793)")
    assert abs(reference.binding_ev(e) - 2.793) < 2e-3


def curve(p):
    """The clamped-proton energy curve: one solve per R0, each in its own
    fresh program (that is what Program.sweep does)."""
    t0 = time.time()
    s = p.sweep("clamp", R0=CURVE_R)
    wits = list(s.witnesses)
    for r, w in zip(CURVE_R, wits):
        flag = "" if w.converged else "   (NOT converged)"
        print(f"  R = {r:<5} E = {w.objective:.6f}{flag}")
    print(f"curve: {len(CURVE_R)} points in {time.time() - t0:.1f} s")
    return s.objective, wits


def check_curve(es, wits, rb, eb):
    # every point of the curve converged, and the curve brackets the bond solve
    assert all(w.converged for w in wits), "a curve point failed"
    i = int(np.argmin(es))
    assert CURVE_R[i - 1] < rb < CURVE_R[i + 1]
    assert es[i] >= eb - 1e-6                    # the joint solve is the minimum
    # dissociation: far apart the energy heads for H + p at -0.5
    assert -0.52 < es[-1] < -0.50

    # the vibration: curvature of the parabola through the three fit points
    idx = [CURVE_R.index(r) for r in FIT_R]
    k, _, _ = reference.fit_curvature(np.array(FIT_R), es[idx])
    nu = reference.harmonic_cm1(k)
    print(f"curvature k = {k:.4f} Hartree/a0^2  ->  {nu:.0f} cm^-1 harmonic"
          f"  (measured omega_e = {reference.OMEGA_E_MEASURED})")
    assert abs(nu - reference.OMEGA_E_MEASURED) < 25.0
    return k, nu


def draw(es, rb, eb, nu):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=160)
    rs = np.array(CURVE_R)
    ax.plot(rs, es, "-o", color="#2a6f97", lw=2.0, ms=4)
    ax.axhline(-0.5, ls="--", color="0.7", lw=1.2)
    ax.annotate("H + p, far apart", (4.6, -0.497), fontsize=10, color="0.45")
    ax.plot([rb], [eb], "o", ms=11, mfc="none", mec="#e07a1f", mew=2.2)
    ax.annotate(f"joint minimum\nR = {rb:.4f},  E = {eb:.5f}",
                (rb + 0.25, eb + 0.004), fontsize=10)
    ax.set_xlabel("proton separation R  (Bohr radii)")
    ax.set_ylabel("total energy  (Hartree)")
    ax.set_title("H$_2^+$: the bond length is an unknown of the solve\n"
                 f"{reference.bond_angstrom(rb):.4f} Å,  "
                 f"D$_e$ = {reference.binding_ev(eb):.3f} eV,  "
                 f"harmonic $\\tilde\\nu$ = {nu:.0f} cm$^{{-1}}$ "
                 f"($\\omega_e$ = {reference.OMEGA_E_MEASURED})")
    fig.tight_layout()
    fig.savefig(here / "h2plus.png", bbox_inches="tight")
    print(f"wrote {here / 'h2plus.png'}")


if __name__ == "__main__":
    p, w, rb = solve()
    check_bond(w, rb)
    eb = float(w.objective)
    if "--no-plot" in sys.argv:
        sys.exit(0)
    es, cw = curve(p)
    k, nu = check_curve(es, cw, rb, eb)
    draw(es, rb, eb, nu)
