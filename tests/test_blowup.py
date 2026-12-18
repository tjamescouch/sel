"""Tests for the self-similar blow-up PDE + eigenvalue selection family."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "blowup"
_spec = importlib.util.spec_from_file_location("blowup_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


@pytest.fixture(scope="module")
def solved():
    prog = sel.Program((here / "blowup.sel").read_text())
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


def test_the_ladder_window_finds_exactly_the_modes_in_it():
    # blow-up ladder report (17 Dec 2026): lam held fixed as data turns
    # the mode hunt into a 1-D landscape; each dip, polished by the joint
    # selection from a cold sweep start, is a shooting mode -- no
    # per-mode bounds, no tuned seeds. The full window is run.py's
    # ladder; this pins the inner four from the same recipe.
    import sys
    # seed sys.modules so run.py's `import reference` binds THIS
    # example's module whatever ran earlier in the process
    saved = sys.modules.get("reference")
    sys.modules["reference"] = reference
    try:
        _rs = importlib.util.spec_from_file_location("blowup_run", here / "run.py")
        run_mod = importlib.util.module_from_spec(_rs)
        _rs.loader.exec_module(run_mod)
    finally:
        if saved is not None:
            sys.modules["reference"] = saved
        else:
            sys.modules.pop("reference", None)
    lams, obj, found = run_mod.ladder(window=(-6.0, 4.0), step=0.5)
    refs = reference.all_modes(-6.0, 4.0)
    assert len(refs) == 4
    assert len(found) == len(refs)
    ys = np.linspace(0.0, reference.L, 121)
    for (lam, w), r in zip(found, refs):
        assert abs(lam - r) < 1e-6, (lam, r)
        _, F_ref = reference.exact_mode((r - 0.05, r + 0.05), ys)
        F_sel = reference.sel_profile(w, ys, vname="vp")
        assert np.max(np.abs(F_sel - F_ref)) < 1e-6
