"""The helium example: the -Z^2 yardstick, the Pekeris energy, the
measured ionization energy, the pinned refusal to certify, and the
emergent exchange symmetry -- every README claim."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "helium"
_spec = importlib.util.spec_from_file_location("helium_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


def test_helium_to_microhartree_with_an_honest_refusal():
    p = sel.load(here / "helium.sel")
    w0 = p.run("noee")
    assert w0.converged and abs(w0.objective + 4.0) < 1e-6

    w = p.run("atom")
    assert w.converged and w.violation < 1e-8
    e = float(w.objective)
    # above Pekeris, as a true variational bound must be (a smaller
    # box dipped below, which no bound can)
    assert 0.0 < e - reference.E_PEKERIS < 5e-6
    chi = reference.ionization_ev(e)
    assert abs(chi - reference.ION_EV_MEASURED) < 1e-3

    # the witness refuses to certify 216 degrees of freedom, by name
    assert w.certified is False
    assert any("unresolved basis" in c for c in w.caveats)

    # an independent algorithm, same discretization: the eigensolve is
    # the global discrete optimum and must agree with the iterate
    we = p.run("atom", via="eigen disc v: cheb(6, 6, 6) quad 20")
    assert we.converged and abs(float(we.objective) - e) < 1e-7
    assert any("null norm directions" in c for c in we.caveats)

    # exchange symmetry emerges, unimposed
    v = w["v"]

    def psi(x, y, z):
        return np.exp(-1.7 * (x + y + 2.0 * z) / 2.0) * np.asarray(v(x, y, z))

    r, D = reference.pair_density(psi, n_r=40, r_max=3.5, n_u=24)
    assert float(np.max(np.abs(D - D.T)) / np.max(D)) < 1e-3
    _, r_mean = reference.radial_moments(r, D)
    assert abs(r_mean - reference.R_MEAN_PEKERIS) / reference.R_MEAN_PEKERIS < 0.015


def test_hydrogen_anion_bound_through_correlation():
    # same energy density, Zq = 1: two independent electrons cannot
    # bind H- (-0.5 with one at infinity); the selection finds it
    # bound, and the bound is variational -- between exact and -0.5
    p = sel.load(here / "helium.sel")
    w = p.run("anion")
    assert w.converged and w.violation < 1e-8
    e = float(w.objective)
    assert reference.E_H_MINUS < e < -0.5
    ea = reference.affinity_ev(e)
    assert abs(ea - reference.EA_EV_MEASURED) < 3e-3
