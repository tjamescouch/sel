"""The catenoid example's claims, pinned: a converged film is the
closed-form catenoid; past the existence limit the aliased number is
refused and the quadrature is named."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "catenoid"
_spec = importlib.util.spec_from_file_location("catenoid_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

SRC = (EX / "catenoid.sel").read_text()


def test_the_film_at_unit_separation_is_the_closed_form_catenoid():
    w = sel.Program(SRC).run("catenoid")          # H = 1.0 as pasted
    assert w.converged
    assert abs(float(w.objective) - reference.area_exact(1.0)) < 1e-4
    v = w["v"]
    ts = np.linspace(-1.0, 1.0, 200)
    vs = np.array([float(v(t)) for t in ts])
    rs = np.exp(-np.logaddexp(0.0, vs) * (1.0 - ts ** 2))
    gap = float(np.max(np.abs(rs - reference.profile_exact(1.0, ts))))
    assert gap < 1e-3


def test_past_the_existence_limit_the_aliased_number_is_refused():
    w = sel.Program(SRC).edit(H="H = 1.5").run("catenoid")
    assert not w.converged
    assert float(w.objective) < reference.TWO_DISKS
    assert "under-resolved" in (w.note or "")
