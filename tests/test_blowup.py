"""Tests for the self-similar blow-up PDE + eigenvalue selection family."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "blowup"
_spec = importlib.util.spec_from_file_location("blowup_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


@pytest.fixture(scope="module")
def solved():
    prog = sel.Program((here / "blowup.sel").read_text(),
                       data=dict(L=reference.L, A=reference.A))
    return {name: prog.run(name) for name, _, _ in reference.MODES}


@pytest.mark.parametrize("name,bracket,tol_lam,tol_F", [
    ("mode0", (-0.8, 0.0), 2e-4, 2e-3),
    ("mode1", (0.5, 1.4), 1e-8, 1e-6),
    ("mode2", (2.0, 3.0), 5e-6, 1e-4),
])
def test_blowup_mode_matches_rk45_shooting(solved, name, bracket, tol_lam, tol_F):
    w = solved[name]
    ys = np.linspace(0.0, reference.L, 121)
    lam_sel = float(w["lam"])
    F_sel = reference.sel_profile(w, ys)
    lam_ref, F_ref = reference.exact_mode(bracket, ys)
    assert abs(lam_sel - lam_ref) < tol_lam
    assert np.max(np.abs(F_sel - F_ref)) < tol_F
