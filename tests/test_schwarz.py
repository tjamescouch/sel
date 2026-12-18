"""The minimal-surface example: both argmin results are measured by an
independent explicit triangulation (examples/files/schwarz/reference.py) —
area against the closed form and against the published Schwarz P
constant, genus against the published topology."""
import importlib.util
import pathlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("scipy")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "schwarz"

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


def test_genus_refuses_a_vertex_joined_chain():
    # F45: two tetrahedron surfaces sharing one vertex have an even chi,
    # so the old parity-only check reported a (meaningless) genus
    base = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    tet = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    first = base[tet]
    second = (base + np.array([1.0, 0, 0]))[tet]   # shares the vertex (1,0,0)
    soup = np.concatenate([first, second])
    with pytest.raises(ValueError, match="non-manifold"):
        reference.genus(soup, 4)   # fits in the cell: nothing wraps away
