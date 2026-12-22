"""The rational NURBS surface fitting example: both the rational NURBS fit and
the uniform-weight B-spline fit are verified against an independent sel-free
numpy/scipy reference (examples/files/nurbs/reference.py)."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("scipy")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "nurbs"

_spec = importlib.util.spec_from_file_location("nurbs_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)


def test_rational_nurbs_fit_matches_scipy_and_beats_bspline():
    p = sel.load(EX / "nurbs.sel")
    wn = p.run("nurbs")
    assert wn.converged
    wb = p.run("bspline")
    assert wb.converged

    P = np.asarray(wn["P"], dtype=float)
    W = np.exp(np.asarray(wn["lw"], dtype=float))
    Pb = np.asarray(wb["Pb"], dtype=float)

    # Basis partition of unity, non-negativity, clamped corners, convex hull
    ts = np.linspace(0.0, 1.0, 41)
    BU = reference.basis_matrix(reference.U, 3, ts)
    BV = reference.basis_matrix(reference.V, 3, ts)
    assert np.allclose(BU.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(BV.sum(axis=1), 1.0, atol=1e-12)
    assert BU.min() >= -1e-15 and BV.min() >= -1e-15

    S = reference.eval_nurbs(P, W, ts, ts)
    for (iu, iv), (ci, cj) in [((0, 0), (0, 0)), ((-1, 0), (-1, 0)),
                               ((0, -1), (0, -1)), ((-1, -1), (-1, -1))]:
        assert np.allclose(S[iu, iv], P[ci, cj], atol=1e-12)
    for c in range(3):
        assert S[..., c].min() >= P[..., c].min() - 1e-12
        assert S[..., c].max() <= P[..., c].max() + 1e-12

    # Uniform B-spline agrees with closed-form linear least squares
    Pb_ref, mse_b_ref = reference.solve_bspline_exact()
    assert abs(float(wb.objective) - mse_b_ref) < 1e-10
    assert np.max(np.abs(Pb - Pb_ref)) < 1e-6

    # Rational NURBS agrees with scipy L-BFGS-B and strongly beats B-spline
    P_ref, W_ref, obj_ref = reference.solve_nurbs_scipy()
    mse_n = reference.fit_mse(P, W)
    assert abs(float(wn.objective) - obj_ref) < 1e-7
    assert np.max(np.abs(P - P_ref)) < 1e-4
    assert np.max(np.abs(W - W_ref)) < 1e-4
    assert mse_n < float(wb.objective) / 20.0
