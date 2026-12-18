"""The h2plus example: the joint wavefunction-and-bond-length solve against
the exact Born-Oppenheimer benchmark, and the vibration frequency read off
the curvature of the clamped curve."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "h2plus"
_spec = importlib.util.spec_from_file_location("h2plus_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


def test_the_bond_length_is_an_unknown_of_the_solve():
    p = sel.load(here / "h2plus.sel")
    w = p.run("bond")
    assert w.converged and w.violation < 1e-8, w.note
    e = float(w.objective)
    rb = float(np.asarray(w["Rb"]))
    assert abs(e - reference.E_MIN_EXACT) < 2e-5
    # a true variational bound sits ABOVE exact (at Xm = 9 the box
    # truncation let it dip 3e-8 below; F90). E_MIN_EXACT is the
    # benchmark rounded to ten digits, so allow that rounding: the
    # solve can land within 5e-10 of it and the sign of a difference
    # smaller than the rounding means nothing (F104)
    assert e > reference.E_MIN_EXACT - 1e-9
    assert abs(rb - reference.R_E_EXACT) < 1e-3
    assert abs(reference.bond_angstrom(rb) - 1.0569) < 1e-3
    assert abs(reference.binding_ev(e) - 2.793) < 2e-3


def test_the_curvature_gives_the_vibration_frequency():
    src = (here / "h2plus.sel").read_text()
    rs = np.array([1.9, 2.0, 2.1])
    es = []
    for r in rs:
        w = sel.Program(src, data={"R0": float(r)}).run("clamp")
        assert w.converged, f"R0={r}: {w.note}"
        es.append(float(w.objective))
    k, r_min, _ = reference.fit_curvature(rs, np.array(es))
    assert abs(r_min - reference.R_E_EXACT) < 5e-3
    nu = reference.harmonic_cm1(k)
    assert abs(nu - reference.OMEGA_E_MEASURED) < 25.0


def test_the_far_end_of_the_curve_is_pinned():
    # F90: the README's curve claims were drawn but not tested; the far
    # points are where the old decay rate b = 0.7 R failed
    here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "h2plus"
    src = (here / "h2plus.sel").read_text()
    es = {}
    for r in (4.0, 6.0):
        w = sel.Program(src, data={"R0": float(r)}).run("clamp")
        assert w.converged, f"R0={r}: {w.note}"
        es[r] = float(w.objective)
    # dissociating toward H + p at -0.5, monotonically from above
    assert es[4.0] < es[6.0] < -0.5
    assert es[6.0] - (-0.5) < 0.02
