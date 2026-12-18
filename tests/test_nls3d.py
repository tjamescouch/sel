"""examples/files/nls3d: the 3D supercritical cubic NLS self-similar collapse
profile Q(y) = u + i w and BOTH nonlinear eigenvalues (peak amplitude A,
collapse rate b) solved jointly, each branch verified against independent
SciPy RK45 shooting + root-finding on the radiation condition."""

import importlib.util
import pathlib
import sys

import numpy as np
import pytest

import sel

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "nls3d"
spec = importlib.util.spec_from_file_location("nls3d_reference", here / "reference.py")
reference = importlib.util.module_from_spec(spec)
sys.modules["nls3d_reference"] = reference
spec.loader.exec_module(reference)

SRC = (here / "nls3d.sel").read_text()

CASES = {
    # name: (A_expected, b_expected, tol_eig, tol_Q)
    "ground": (1.8859400, 0.9177809, 1e-2, 1e-2),
    "branch1": (0.8300286, 0.3141721, 5e-4, 5e-4),
    "branch2": (0.9173498, 0.2122932, 1e-6, 1e-4),
}


@pytest.mark.parametrize("branch", list(CASES))
def test_branch_matches_independent_shooting(branch):
    name, L, A0, b0, d, _label = next(b for b in reference.BRANCHES if b[0] == branch)
    w = sel.Program(SRC).edit(L=f"L  = {L}", A0=f"A0 = {A0}",
                              b0=f"b0 = {b0}", d=f"d  = {d}").run(
        "nls3d_far" if branch == "branch2" else "nls3d")
    assert w.converged, w.note
    A_sel, b_sel = float(w["A"]), float(w["b"])
    A_exp, b_exp, tol_eig, tol_Q = CASES[name]
    # the branch the solver discovers is the expected one
    np.testing.assert_allclose([A_sel, b_sel], [A_exp, b_exp], atol=1e-4)
    # and the independent shooting solve confirms it: refined from the SEL
    # answer, the root barely moves, and the whole profile agrees
    A_ref, b_ref = reference.shoot(A_sel, b_sel, L)
    assert abs(A_sel - A_ref) < tol_eig
    assert abs(b_sel - b_ref) < tol_eig
    ys = np.linspace(reference.Y0, L, 241)
    u_sel, w_sel = reference.sel_profile(w, L, ys, d)
    u_ref, w_ref = reference.profile(A_ref, b_ref, L, ys)
    assert float(np.max(np.hypot(u_sel - u_ref, w_sel - w_ref))) < tol_Q
