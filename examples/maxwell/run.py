"""Solve Maxwell's equations in tensor form for a radiating dipole, verify
the covariant contractions (eta, epsilon) against numpy einsums, check the
whole field against an independent FDTD (Yee) solve (reference.py), and
draw the light cone the selection found.

    python examples/maxwell/run.py          # about 2 minutes; writes maxwell.png
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent

OM = 2 * np.pi * 2.0          # the dipole rings twice per light-crossing
SIG = 0.1
TEND = 0.5                    # half a light-crossing: no reflections yet


# ---------------------------------------------------------------- solve

def solve():
    p = sel.load(here / "maxwell.sel",
                 data=dict(om=OM, sg=SIG, Tend=TEND,
                           eta=reference.ETA, eps=reference.EPS))
    t0 = time.time()
    w = p.run("em")
    print(w)
    print(f"[{time.time() - t0:.1f} s: three Chebyshev fields, "
          f"{3 * 12 * 16 * 16:,} coefficients, one spacetime integral]")
    assert w.converged
    return w


# ---------------------------------------------------------------- check

def check(w):
    # 1. the program's index contractions (eta eta F, 1/2 eps F) equal
    # explicit numpy einsums of the same solved tensor
    Ffn, Fup, Ftil = w.fn("F"), w.fn("Fup"), w.fn("Ftil")
    err = 0.0
    for (t, x, y) in [(0.11, 0.3, 0.55), (0.27, 0.62, 0.41), (0.44, 0.48, 0.7)]:
        Fm = np.asarray(Ffn(t, x, y))
        err = max(err, np.abs(Fm + Fm.T).max(),
                  np.abs(np.asarray(Fup(t, x, y))
                         - np.einsum("mp,nq,pq->mn", reference.ETA, reference.ETA, Fm)).max(),
                  np.abs(np.asarray(Ftil(t, x, y))
                         - 0.5 * np.einsum("mpq,pq->m", reference.EPS, Fm)).max())
    print(f"F antisymmetric; eta/epsilon contractions vs numpy einsum: "
          f"max |diff| = {err:.2e}")
    assert err < 1e-12

    # 2. an independent FDTD solve (Yee leapfrog, 240x240, PEC walls),
    # with the SEL field evaluated at the Yee grid's own staggered points
    n = 240
    t0 = time.time()
    Ex, Ey, Bz, c, v, dt = reference.yee_fdtd(n, TEND, OM, SIG)
    print(f"FDTD reference: {int(round(TEND / dt))} Yee steps on a {n}x{n} grid, "
          f"{time.time() - t0:.1f} s")
    fns = [w.fn(nm, grid=True) for nm in ("f1", "f2", "f3")]
    Ex_s, Ey_s, Bz_s = reference.eval_at_yee(*fns, n, TEND, dt, c, v)
    for name, a, b in [("Ex", Ex_s, Ex), ("Ey", Ey_s, Ey), ("Bz", Bz_s, Bz)]:
        rel = np.linalg.norm(a - b) / np.linalg.norm(b)
        print(f"  {name}: relative L2 difference {rel:.2e}")
        assert rel < 2e-2


# ----------------------------------------------------------------- draw

def draw(w):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f1, f2, f3 = (w.fn(nm, grid=True) for nm in ("f1", "f2", "f3"))
    fig, (axc, axs) = plt.subplots(1, 2, figsize=(12.6, 6.2), dpi=160,
                                   gridspec_kw={"width_ratios": [1, 1.08]})

    # the light cone: Ex broadside (on the slice x = 1/2), over all of spacetime
    nt, ny = 220, 220
    tg = np.linspace(0, TEND, nt)
    yg = np.linspace(0, 1, ny)
    TT, YY = np.meshgrid(tg, yg, indexing="ij")
    cone = np.asarray(f1(TT, np.full_like(TT, 0.5), YY))
    vmax = np.abs(cone).max()
    axc.imshow(cone, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
               extent=[0, 1, 0, TEND], aspect="auto")
    for sgn in (-1, 1):
        axc.plot([0.5, 0.5 + sgn * TEND], [0, TEND], "--", color="0.25", lw=1.1)
    axc.set_xlabel("y"), axc.set_ylabel("t")
    axc.set_title("the light cone, found not imposed:\nEx(t, x = 1/2, y); "
                  "dashed: speed-of-light rays", fontsize=10, color="0.3")

    # the final snapshot: B with the E field over it
    ng = 160
    g = np.linspace(0, 1, ng)
    GX, GY = np.meshgrid(g, g, indexing="ij")
    tt = np.full_like(GX, TEND)
    B = -np.asarray(f3(tt, GX, GY))
    vmax = np.abs(B).max()
    axs.imshow(B.T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
               extent=[0, 1, 0, 1])
    qs = np.linspace(0.04, 0.96, 24)
    QX, QY = np.meshgrid(qs, qs, indexing="ij")
    tq = np.full_like(QX, TEND)
    U = np.asarray(f1(tq, QX, QY))
    V = np.asarray(f2(tq, QX, QY))
    axs.quiver(QX, QY, U, V, color="0.15", width=0.0024, scale=0.55)
    axs.set_xlim(0, 1), axs.set_ylim(0, 1)
    axs.set_aspect("equal"), axs.set_xticks([]), axs.set_yticks([])
    axs.set_title("t = 1/2: the magnetic field, the electric field over it\n"
                  "(FDTD, a different discretisation, is 1e-3 away)",
                  fontsize=10, color="0.3")

    fig.suptitle("Maxwell in tensor form:  d_mu F^{mu nu} = J^nu,  "
                 "d_mu Ftil^mu = 0  --  solved for the tensor F, as one "
                 "spacetime least-squares selection", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.85, bottom=0.08, wspace=0.1)
    fig.savefig(here / "maxwell.png")
    print(f"wrote {here / 'maxwell.png'}")


if __name__ == "__main__":
    w = solve()
    check(w)
    if "--no-plot" not in sys.argv:
        draw(w)
