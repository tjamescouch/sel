"""examples/files/tunneling: the double-well tunnelling splitting read off
the solved states. Pins the README's claims at both ends of the sweep: the
boundary-flux expression agrees with a 40-digit control at a = 2.0 (gap
0.048) and at a = 4.0 (gap 2.1e-17, six orders below where subtracting the
two float64 energies stops working), the states are parity-pure, via eigen
cross-checks the energies, and an under-resolved quadrature is refused."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "tunneling"
_spec = importlib.util.spec_from_file_location("tunneling_reference",
                                               here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


def _solve(a):
    p = sel.load(here / "tunneling.sel").edit(a=f"a = {a!r}")
    w0 = p.run("w0")
    w1 = p.run("w1")
    assert w0.converged and w1.converged, (w0.note, w1.note)
    val = lambda n: float(np.asarray(p.ev.value(p.eval(n))))  # noqa: E731
    return p, w0, w1, val


def test_the_flux_expression_matches_the_control_at_a_moderate_gap():
    p, w0, w1, val = _solve(2.0)
    ref = reference.gap(2.0)
    assert abs(val("split") - ref) < 1e-6 * ref
    assert abs(float(w0.objective) - reference.e0(2.0)) < 3e-10
    assert abs(float(w1.objective) - reference.e1(2.0)) < 3e-10
    # the protection the formula leans on, measured
    assert abs(val("parity0") - 1.0) < 1e-8
    assert abs(val("parity1") + 1.0) < 1e-8
    # cross-route: eigen lands the same pair from no start at all
    we0 = p.run("w0", via="eigen disc v0: cheb(96) quad 128")
    assert we0.converged
    assert abs(float(we0.objective) - reference.e0(2.0)) < 1e-13


def test_the_splitting_survives_six_orders_below_the_subtraction_floor():
    p, w0, w1, val = _solve(4.0)
    ref = reference.gap(4.0)          # 2.08e-17, from 40-digit mpmath
    assert abs(val("split") - ref) < 1e-6 * ref
    # subtracting the two energies is hopeless here: off by at least an
    # order of magnitude (it lands near the 1e-12 arithmetic floor)
    sub = float(w1.objective) - float(w0.objective)
    assert abs(sub - ref) > 10 * ref
    # the box costs both states 6e-8 -- common mode, the gap never sees it
    assert abs(float(w0.objective) - reference.e0(4.0)) < 1e-7
    assert abs(val("parity0") - 1.0) < 1e-8
    assert abs(val("parity1") + 1.0) < 1e-8


def test_an_under_resolved_quadrature_is_refused():
    p = sel.load(here / "tunneling.sel")
    w = p.run("w0", via="newton disc v0: cheb(96) start v0: sw0")
    assert not w.converged
