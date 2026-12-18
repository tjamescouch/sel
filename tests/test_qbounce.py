"""The qbounce example: the neutron's gravitational eigenvalues against the
Airy zeros, and the conversion to micrometres."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "qbounce"
_spec = importlib.util.spec_from_file_location("qbounce_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


def test_the_eigenvalues_are_the_airy_zeros_to_ten_digits():
    p = sel.load(here / "qbounce.sel")
    eigs = []
    for name in ("n1", "n2", "n3"):
        w = p.run(name)
        assert w.converged and w.violation < 1e-8, f"{name}: {w.note}"
        eigs.append(float(w.objective))
    err = np.abs(np.array(eigs) - reference.EIGS_EXACT)
    assert err.max() < 2e-9, err

    # the unit of height is 7.4 micrometres, so the ground state turns
    # around near 13.7 um with an energy of 1.4 peV
    assert 7.39 < reference.L_UM < 7.40
    heights = reference.turning_heights_um(eigs)
    assert np.allclose(heights, [13.72, 23.99, 32.40], atol=0.01)
    pevs = reference.energies_pev(eigs)
    assert abs(pevs[0] - 1.41) < 0.01
