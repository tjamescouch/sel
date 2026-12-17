"""The minimal-surface example: both argmin results are measured by an
independent explicit triangulation (examples/schwarz/reference.py) —
area against the closed form and against the published Schwarz P
constant, genus against the published topology."""
import importlib.util
import pathlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("scipy")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "schwarz"

_spec = importlib.util.spec_from_file_location("schwarz_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

N = 32


def test_two_starts_find_schwarz_p_and_neovius():
    p = sel.load(EX / "schwarz.sel")
    neovius = p.run("schwarz")
    assert neovius.converged
    schwarz_p = p.run("schwarz", start={"a": np.full(5, 0.01)})
    assert schwarz_p.converged

    tp = reference.triangulate(reference.field_on_grid(np.asarray(schwarz_p["a"]), N))
    tn = reference.triangulate(reference.field_on_grid(np.asarray(neovius["a"]), N))

    # closed-form area == explicit triangle area, for both fields
    assert abs(float(schwarz_p.objective) - reference.area(tp, N)) < 0.02
    assert abs(float(neovius.objective) - reference.area(tn, N)) < 0.04

    # the minima are the published surfaces: P by area and genus,
    # Neovius by genus
    assert abs(float(schwarz_p.objective) - reference.P_AREA) < 0.02
    assert reference.genus(tp, N) == reference.P_GENUS
    assert reference.genus(tn, N) == reference.NEOVIUS_GENUS
