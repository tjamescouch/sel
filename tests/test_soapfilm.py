"""The soap-film example: the SEL solution of the minimal-surface problem
agrees with the independent finite-difference minimisation
(examples/soapfilm/reference.py) on a smaller grid."""
import importlib.util
import pathlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "soapfilm"

_spec = importlib.util.spec_from_file_location("soapfilm_reference", EX / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)


def test_soapfilm_matches_finite_differences():
    p = sel.load(EX / "soapfilm.sel")
    w = p.run("area")
    assert w.converged

    n = 32
    xs = np.linspace(0, 1, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    g = reference.boundary(X, Y)
    U = g + X * (1 - X) * Y * (1 - Y) * np.asarray(w.fn("v", grid=True)(X, Y))

    U_fd, area_fd = reference.fd_minimal_surface(g, n)
    assert abs(w.objective - area_fd) < 2e-3          # two discretisations of one area
    assert np.max(np.abs(U - U_fd)) < 2e-2            # worst case sits at the wavy edge
    # the boundary is exact by construction
    np.testing.assert_allclose(U[:, 0], g[:, 0], atol=1e-12)
    np.testing.assert_allclose(U[0, :], 0.0, atol=1e-12)
