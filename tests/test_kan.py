"""The KAN example: the trained net generalises and its edges are the
parts of the target formula, measured entirely by the sel-free
reference (examples/files/kan/reference.py)."""
import importlib.util
import pathlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "kan"

_spec = importlib.util.spec_from_file_location("kan_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)


def test_kan_recovers_the_parts():
    p = sel.load(EX / "kan.sel")
    w = p.run("kan")
    assert w.converged
    assert float(w.objective) < 1e-4
    A, B = np.asarray(w["A"]), np.asarray(w["B"])

    # generalisation, with numpy doing the forward pass
    X = reference.samples(400, offset=10_000)
    assert np.mean((reference.forward(A, B, X) - reference.target(X)) ** 2) < 1e-3

    # readability: each edge matches its part of the formula
    s = np.linspace(-1, 1, 401)
    r2_sin, _ = reference.affine_r2(reference.edge(A[0, 0], s), np.sin(np.pi * s))
    r2_sq, _ = reference.affine_r2(reference.edge(A[0, 1], s), s ** 2)
    assert r2_sin > 0.99 and r2_sq > 0.99

    inner = reference.edge(A[0, 0], reference.samples(600)[:, 0]) \
        + reference.edge(A[0, 1], reference.samples(600)[:, 1])
    t = np.linspace(inner.min(), inner.max(), 401)
    g = reference.edge(B[0, 0], t)
    assert g.min() > 0
    r2_exp, _ = reference.affine_r2(np.log(g), t)
    assert r2_exp > 0.99
