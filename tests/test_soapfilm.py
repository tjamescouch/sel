"""The soap-film example: the SEL solution of the minimal-surface problem
agrees with the independent finite-difference minimisation
(examples/files/soapfilm/reference.py) on a smaller grid."""
import importlib.util
import pathlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "files" / "soapfilm"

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


@pytest.mark.parametrize("a", ["0.4", "0.6"])
def test_the_film_certifies_with_budget_to_spare(a):
    """L-BFGS alone ran out its 5000 steps, landing on either side of the
    gradient test; the shipped chain must stop because it is done."""
    text = (EX / "soapfilm.sel").read_text()
    assert "a = 0.4 " in text or "a = 0.4\n" in text
    w = sel.Program(text.replace("a = 0.4", f"a = {a}", 1)).run("area")
    assert w.certified, w.note
    assert w.grad_norm < 1e-8 and w.iterations < 50


def test_pringle_matches_finite_differences():
    """The second wire (pringle.sel): all four edges sculpted, the film a
    hyperbolic-paraboloid vault; same independent FD check."""
    p = sel.load(EX / "pringle.sel")
    w = p.run("tent")
    assert w.converged

    n = 32
    xs = np.linspace(0, 1, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    g = reference.pringle_boundary(X, Y)
    U = g + X * (1 - X) * Y * (1 - Y) * np.asarray(w.fn("v", grid=True)(X, Y))

    U_fd, area_fd = reference.fd_minimal_surface(g, n)
    assert abs(w.objective - area_fd) < 4e-3
    assert np.max(np.abs(U - U_fd)) < 2e-2
    np.testing.assert_allclose(U[:, 0], g[:, 0], atol=1e-12)   # exact boundary
    # the saddle: the centre sits between the dipped x-edge midpoints
    # (-0.45) and the arched y-edge midpoints (+0.45)
    mid = U[n // 2, n // 2]
    assert g[0, n // 2] < mid < g[n // 2, 0]
