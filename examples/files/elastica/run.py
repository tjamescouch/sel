"""Sweep the load on Euler's elastica from a cold start every time, check
the straight rod below the critical load and the buckled branch above it
against the exact elliptic pitchfork and scipy's solve_bvp, and draw the
bifurcation.

    python examples/files/elastica/run.py          # about 30 s; writes elastica.png
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
SRC = (here / "elastica.sel").read_text()
LOADS = [4.0, 8.0, 10.5, 13.0, 16.0, 20.0]
SS = np.linspace(0.0, 1.0, 400)


# ---------------------------------------------------------------- solve

def solve():
    rows = []
    t0 = time.time()
    for lam in LOADS:
        w = sel.Program(SRC).edit(lam=f"lam = {lam}").run("elastica")
        assert w.converged, f"lam={lam} did not converge"
        th = w["th"]
        ths = np.array([float(th(s)) for s in SS])
        if ths[0] < 0:                      # the pitchfork's two arms are
            ths = -ths                      # mirror images; compare one
        rows.append(dict(lam=lam, obj=float(w.objective), ths=ths,
                         th_max=float(np.max(np.abs(ths)))))
        print(f"lam={lam:5.1f}: E={rows[-1]['obj']:8.4f}  "
              f"max|th|={np.degrees(rows[-1]['th_max']):6.1f} deg")
    print(f"[{time.time() - t0:.1f} s for {len(LOADS)} cold solves]")
    return rows


# ---------------------------------------------------------------- check

def check(rows):
    for r in rows:
        lam, E, ths = r["lam"], r["obj"], r["ths"]
        if lam < reference.LAM_C:
            # below pi^2 the straight rod is the minimum: E = lam exactly
            assert abs(E - lam) < 1e-6, (lam, E)
            assert r["th_max"] < 1e-3
        else:
            # above it the cold start must escape the straight rod's
            # constrained saddle and land on the buckled branch
            assert E < lam - 1e-2, (lam, E)
            # the amplitude sits on the exact elliptic pitchfork
            a = reference.theta_max_exact(lam)
            assert abs(r["th_max"] - a) < 1e-6, (lam, r["th_max"], a)
            # the whole profile matches the closed-form elliptic solution
            thb = reference.buckled_exact(lam, SS)
            gap = float(np.max(np.abs(ths - thb)))
            assert gap < 1e-6, (lam, gap)
            # and the energies agree
            fine = np.linspace(0.0, 1.0, 4000)
            Eb = reference.energy(fine, reference.buckled_exact(lam, fine), lam)
            assert abs(E - Eb) < 1e-5, (lam, E, Eb)
            print(f"lam={lam:5.1f}: profile vs closed form {gap:.1e}, "
                  f"amplitude vs elliptic {abs(r['th_max'] - a):.1e}, "
                  f"energy vs quadrature {abs(E - Eb):.1e}")
    print("all checks passed")


# ---------------------------------------------------------------- draw

def draw(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.5, 4.6))
    lams_fine = np.linspace(reference.LAM_C, 22.0, 200)
    exact = [np.degrees(reference.theta_max_exact(l)) for l in lams_fine]
    ax1.plot(lams_fine, exact, color="0.6", lw=1.2,
             label="exact: $\\sqrt{\\lambda} = 2K(\\sin\\frac{\\theta_m}{2})$")
    ax1.plot(np.linspace(3, reference.LAM_C, 20), np.zeros(20), color="0.6", lw=1.2)
    ax1.axvline(reference.LAM_C, color="tab:red", ls="--", lw=1.2,
                label="$\\lambda_c = \\pi^2$")
    ax1.plot([r["lam"] for r in rows], [np.degrees(r["th_max"]) for r in rows],
             "o", color="tab:blue", label="SEL, cold start")
    ax1.set_xlabel("load $\\lambda$"); ax1.set_ylabel("max $|\\theta|$ (deg)")
    ax1.set_title("the pitchfork")
    ax1.legend(fontsize=8)

    for r in rows:
        xs, ys = reference.rod_shape(SS, r["ths"])
        ax2.plot(xs, ys, lw=2, label=f"$\\lambda$ = {r['lam']:.1f}")
    ax2.set_title("the rod"); ax2.set_aspect("equal"); ax2.legend(fontsize=7)

    ax3.plot([r["lam"] for r in rows], [r["lam"] for r in rows], "--",
             color="tab:red", label="straight rod, $E = \\lambda$")
    ax3.plot([r["lam"] for r in rows], [r["obj"] for r in rows], "o-",
             color="tab:green", label="what SEL found")
    ax3.axvline(reference.LAM_C, color="0.6", ls=":")
    ax3.set_xlabel("load $\\lambda$"); ax3.set_ylabel("energy")
    ax3.set_title("the energy splits at $\\pi^2$")
    ax3.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(here / "elastica.png", dpi=150)
    print(f"wrote {here / 'elastica.png'}")


if __name__ == "__main__":
    rows = solve()
    check(rows)
    if "--no-plot" not in sys.argv:
        draw(rows)
