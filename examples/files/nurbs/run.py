"""Rational NURBS surface fitting in one argmin: optimise the 7x6 control net
and its rational weights through Cox-de Boor to fit a blooming calla lily,
checked against an independent numpy/scipy reference (reference.py, sel-free).

    python examples/files/nurbs/run.py
"""
import pathlib

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent


def solve():
    p = sel.load(here / "nurbs.sel")
    wn = p.run("nurbs")
    print(wn)
    assert wn.converged
    wb = p.run("bspline")
    print(wb)
    assert wb.converged
    P = np.asarray(wn["P"], dtype=float)
    W = np.exp(np.asarray(wn["lw"], dtype=float))
    Pb = np.asarray(wb["Pb"], dtype=float)
    return P, W, float(wn.objective), Pb, float(wb.objective)


def check(P, W, obj_n, Pb, obj_b):
    # 1. Cox-de Boor basis invariants: partition of unity and non-negativity
    ts = np.linspace(0.0, 1.0, 41)
    BU = reference.basis_matrix(reference.U, 3, ts)
    BV = reference.basis_matrix(reference.V, 3, ts)
    assert np.allclose(BU.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(BV.sum(axis=1), 1.0, atol=1e-12)
    assert BU.min() >= -1e-15 and BV.min() >= -1e-15

    # 2. Clamped corners interpolate the corner control points and surface stays inside convex hull
    S = reference.eval_nurbs(P, W, ts, ts)
    for (iu, iv), (ci, cj) in [((0, 0), (0, 0)), ((-1, 0), (-1, 0)),
                               ((0, -1), (0, -1)), ((-1, -1), (-1, -1))]:
        assert np.allclose(S[iu, iv], P[ci, cj], atol=1e-12)
    for c in range(3):
        assert S[..., c].min() >= P[..., c].min() - 1e-12
        assert S[..., c].max() <= P[..., c].max() + 1e-12

    # 3. Uniform B-spline matches the closed-form linear least-squares solution
    Pb_ref, mse_b_ref = reference.solve_bspline_exact()
    print(f"B-spline MSE: sel {obj_b:.6e}, exact lstsq {mse_b_ref:.6e}, "
          f"max |dP| = {np.max(np.abs(Pb - Pb_ref)):.2e}")
    assert abs(obj_b - mse_b_ref) < 1e-10
    assert np.max(np.abs(Pb - Pb_ref)) < 1e-6

    # 4. Rational NURBS matches scipy L-BFGS-B and sharply beats uniform weights
    P_ref, W_ref, obj_ref = reference.solve_nurbs_scipy()
    mse_n = reference.fit_mse(P, W)
    mse_ref = reference.fit_mse(P_ref, W_ref)
    print(f"NURBS obj:    sel {obj_n:.6e}, scipy {obj_ref:.6e} "
          f"(MSE {mse_n:.6e}, {obj_b / mse_n:.1f}x better than B-spline)")
    assert abs(obj_n - obj_ref) < 1e-7
    assert abs(mse_n - mse_ref) < 1e-7
    assert np.max(np.abs(P - P_ref)) < 1e-4
    assert np.max(np.abs(W - W_ref)) < 1e-4
    assert mse_n < obj_b / 20.0
    return P, W, mse_n, obj_b


def draw(P, W, mse_n, mse_b):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    us = np.linspace(0.0, 1.0, 105)
    vs = np.linspace(0.0, 1.0, 105)
    S = reference.eval_nurbs(P, W, us, vs)

    fig = plt.figure(figsize=(11.2, 5.2), dpi=160)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d", computed_zorder=False)
    ax1.plot_surface(S[..., 0], S[..., 1], S[..., 2], cmap="magma",
                     linewidth=0, antialiased=True, rstride=1, cstride=1)
    ax1.view_init(26, -56)
    ax1.set_aspect("equal")
    ax1.set_box_aspect(None, zoom=1.30)
    ax1.set_axis_off()
    ax1.set_title("bicubic rational NURBS fit", fontsize=11)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d", computed_zorder=False)
    us2 = np.linspace(0.0, 1.0, 65)
    vs2 = np.linspace(0.0, 1.0, 65)
    S2 = reference.eval_nurbs(P, W, us2, vs2)
    ax2.plot_surface(S2[..., 0], S2[..., 1], S2[..., 2], cmap="inferno",
                     linewidth=0, antialiased=True, rstride=1, cstride=1)
    for i in range(P.shape[0]):
        ax2.plot(P[i, :, 0], P[i, :, 1], P[i, :, 2], color="#a8dadc",
                 lw=0.85, ls="--", zorder=5)
    for j in range(P.shape[1]):
        ax2.plot(P[:, j, 0], P[:, j, 1], P[:, j, 2], color="#a8dadc",
                 lw=0.85, ls="--", zorder=5)
    ax2.scatter(P[..., 0].ravel(), P[..., 1].ravel(), P[..., 2].ravel(),
                c=W.ravel(), cmap="cool", s=42, linewidths=0, zorder=6)
    ax2.view_init(26, -56)
    ax2.set_aspect("equal")
    ax2.set_box_aspect(None, zoom=1.30)
    ax2.set_axis_off()
    ax2.set_title("solved control net & rational weights W", fontsize=11)

    fig.suptitle(
        f"Rational NURBS fit vs polynomial B-spline on one 7x6 net: "
        f"RMSE {np.sqrt(mse_n):.4f} vs {np.sqrt(mse_b):.4f} ({mse_b / mse_n:.0f}x lower MSE)",
        fontsize=10.5,
    )
    fig.tight_layout()
    fig.savefig(here / "nurbs.png", facecolor=fig.get_facecolor())
    print(f"wrote {here / 'nurbs.png'}")


if __name__ == "__main__":
    draw(*check(*solve()))
