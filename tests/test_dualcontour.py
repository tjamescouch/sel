"""The dual-contouring example: the argmin's vertices sit on the surface
of the field, measured entirely by the sel-free reference
(examples/files/dualcontour/reference.py)."""
import importlib.util
import pathlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "dualcontour"

_spec = importlib.util.spec_from_file_location("dualcontour_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)


def test_vertices_sit_on_the_surface():
    p = sel.load(EX / "dualcontour.sel")
    w = p.run("surface")
    assert w.converged
    v = np.asarray(w["v"])

    hit = reference.cells_with_crossings()
    assert 400 < hit.sum() < 2500

    X, Y, Z = reference.vertex_positions(v)
    resid = np.abs(reference.field(X, Y, Z))[hit]
    assert resid.max() < 0.3 * reference.H

    # the known degeneracy stays bounded: along the cube's edges the
    # tangent planes cannot pin the edge direction and the vertex
    # slides; most vertices stay in their cell, the sliders still lie
    # on the surface (covered by the residual bound above)
    m = np.abs(v).max(axis=-1)[hit]
    assert (m <= 0.5).sum() / hit.sum() > 0.65   # a cell is +-0.5 of itself (F44)
