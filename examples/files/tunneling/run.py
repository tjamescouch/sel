"""Quantum tunnelling in a double well, measured six orders of magnitude
past the float64 subtraction floor: sweep the well half-separation a from
1.0 to 4.0, solve the tunnelling pair at each step, and read the
splitting E1 - E0 three ways --

  - subtracting the two solved energies (dies at the ~1e-12 arithmetic
    floor: the energies themselves are only that good),
  - Herring's boundary-flux formula as one sel expression over the two
    witnesses (tracks the 40-digit control all the way down to 2e-17),
  - an independent 40-digit mpmath diagonalisation (reference.py).

Every claim in the README is asserted here or in tests/test_tunneling.py.

    python examples/files/tunneling/run.py            # ~3 min; writes tunneling.png
    python examples/files/tunneling/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
EPS64 = np.finfo(np.float64).eps


def _val(p, name):
    return float(np.asarray(p.ev.value(p.eval(name))))


def solve():
    base = sel.load(here / "tunneling.sel")
    rows = []
    for a in reference.SWEEP:
        t0 = time.time()
        p = base.edit(a=f"a = {a!r}")
        w0 = p.run("w0")
        w1 = p.run("w1")
        assert w0.converged and w1.converged, (a, w0.note, w1.note)
        r = dict(a=a, E0=float(w0.objective), E1=float(w1.objective),
                 split=_val(p, "split"),
                 par0=_val(p, "parity0"), par1=_val(p, "parity1"))
        r["sub"] = r["E1"] - r["E0"]
        rows.append(r)
        print(f"a={a}: E0={r['E0']:.15f}  subtraction={r['sub']:+.3e}  "
              f"flux={r['split']:.6e}  reference={reference.gap(a):.6e}  "
              f"({time.time() - t0:.0f} s)")
    return rows


def check(rows):
    for r in rows:
        a = r["a"]
        ref = reference.gap(a)

        # the flux expression tracks the 40-digit control over the whole
        # sweep -- 17 orders of magnitude of splitting -- to better than
        # a part in 1e6
        assert abs(r["split"] - ref) < 1e-6 * ref, (a, r["split"], ref)

        # the energies themselves are float64-good and no better: within
        # 3e-10 up to a = 3.6 (they can land BELOW the true energy -- the
        # variational bound only holds to the arithmetic), and 6e-8 by
        # a = 4.0 where the box walls cost real energy. Both states pay
        # the box, so the gap never sees it.
        assert abs(r["E0"] - reference.e0(a)) < (1e-7 if a > 3.6 else 3e-10), \
            (a, r["E0"])
        # E1's odd-state solve is a touch softer across platforms (review
        # F115 measured 2.0e-9 at a = 1.0 on Linux/jax 0.12): 1e-8, not 3e-10
        assert abs(r["E1"] - reference.e1(a)) < (1e-7 if a > 3.6 else 1e-8), \
            (a, r["E1"])

        # subtraction lives or dies by that arithmetic floor: fine while
        # the gap is above ~1e-8, off by an order of magnitude or more
        # (often with the wrong sign) once it is below ~1e-14
        if ref > 1e-8:
            assert abs(r["sub"] - ref) < 1e-2 * ref, (a, r["sub"], ref)
        if ref < 1e-14:
            assert abs(r["sub"] - ref) > 10 * ref, (a, r["sub"], ref)

        # the protection the flux formula leans on, measured: both states
        # come out parity-pure to ~1e-8 (a tilted well would break this,
        # and with it the estimate). The bar is 1e-8, not 1e-9: the odd
        # state lands at 2.1e-9 on Linux/jax 0.12 (review F115)
        assert abs(r["par0"] - 1.0) < 1e-8 and abs(r["par1"] + 1.0) < 1e-8, (a,)

    print(f"flux vs 40-digit reference: worst relative error "
          f"{max(abs(r['split'] - reference.gap(r['a'])) / reference.gap(r['a']) for r in rows):.1e} "
          f"over gaps {reference.gap(4.0):.1e} .. {reference.gap(1.0):.2f}")

    # cross-route: via eigen (no start at all) lands the same pair at
    # a = 2.0, tighter than newton on the energies themselves
    p = sel.load(here / "tunneling.sel")
    we0 = p.run("w0", via="eigen disc v0: cheb(96) quad 128")
    we1 = p.run("w1", via="eigen disc v1: cheb(96) quad 128")
    assert we0.converged and we1.converged
    assert abs(float(we0.objective) - reference.e0(2.0)) < 1e-13
    assert abs(float(we1.objective) - reference.e1(2.0)) < 1e-13
    print(f"via eigen at a=2.0: E0 within {abs(float(we0.objective) - reference.e0(2.0)):.1e} "
          "of the reference, from no start at all")

    # honesty under the hood: cheb(96) on the default 64-point rule is
    # under-resolved, and sel says so instead of returning the garbage
    wq = p.run("w0", via="newton disc v0: cheb(96) start v0: sw0")
    assert not wq.converged, wq.note
    print("under-resolved quadrature (cheb(96) at the default rule): "
          "NOT converged, as it should be")


def draw(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    As = [r["a"] for r in rows]
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    ax.semilogy(As, [reference.gap(a) for a in As], "-", color="0.35",
                lw=1.5, label="40-digit diagonalisation (mpmath)")
    sub_ok = [(r["a"], r["sub"]) for r in rows if r["sub"] > 0]
    ax.semilogy(*zip(*sub_ok), "s", ms=6, mfc="none", color="#c44e52",
                label="E1 − E0 by subtraction (float64 energies)")
    sub_bad = [(r["a"], abs(r["sub"])) for r in rows if r["sub"] <= 0]
    if sub_bad:
        ax.semilogy(*zip(*sub_bad), "x", ms=7, color="#c44e52",
                    label="subtraction, wrong sign (|value| shown)")
    ax.semilogy(As, [r["split"] for r in rows], "o", ms=5, color="#4c72b0",
                label="boundary-flux expression on the witnesses")
    ax.axhline(EPS64, color="#c44e52", lw=0.8, ls=":")
    ax.text(1.05, EPS64 * 1.8, "float64 ε", color="#c44e52", fontsize=9)
    ax.set_xlabel("well half-separation a")
    ax.set_ylabel("tunnelling splitting  E1 − E0")
    ax.set_title("The splitting read off the witnesses survives six orders "
                 "past the subtraction floor")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(here / "tunneling.png", dpi=130)
    print(f"wrote {here / 'tunneling.png'}")


if __name__ == "__main__":
    rows = solve()
    check(rows)
    if "--no-plot" not in sys.argv:
        draw(rows)
    print("all checks pass")
