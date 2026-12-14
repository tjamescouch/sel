"""v0.7: vector-valued function unknowns, continuum constraints at collocation
points, where-definitions readable from the witness, and grid evaluation."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program, SelError  # noqa: E402


def test_vector_valued_unknown_least_squares():
    p = Program("""
fit = @[u: (R, R) -> R[2]]
  int[x: 0..1, y: 0..1] ((u(x, y)[0] - x * y)^2 + (u(x, y)[1] - (x - y))^2)
fit via newton disc u: cheb(4, 4)
""")
    w = p.run("fit")
    assert w.converged and w.objective < 1e-20
    u = w["u"]
    np.testing.assert_allclose(np.asarray(u(0.3, 0.8)), [0.24, -0.5], atol=1e-8)
    # prelude div/curl on the solved field: div = y - 1, curl = 1 - x
    np.testing.assert_allclose(np.asarray(p.eval("div(u)(0.5, 0.5)")), -0.5, atol=1e-8)
    np.testing.assert_allclose(np.asarray(p.eval("curl(u)(0.25, 0.5)")), 0.75, atol=1e-8)


def test_stokes_with_a_divergence_free_constraint():
    # manufactured from the streamfunction psi* = (x(1-x) y(1-y))^2:
    # u* = (psi_y, -psi_x) is divergence-free, clamps on the boundary, and the
    # force f = -lap u* is computed in-program by autodiff of the analytic psi
    p = Program("""
xi(t) = t * (1 - t)
psi(x, y) = xi(x)^2 xi(y)^2
us1 = dy(psi)
us2(x, y) = 0 - dx(psi)(x, y)
f1(x, y) = 0 - lap(us1)(x, y)
f2(x, y) = 0 - lap(us2)(x, y)

stokes = @[v: (R, R) -> R[2]]
  int[x: 0..1, y: 0..1]
    (0.5 (('[x] u1(x, y))^2 + ('[y] u1(x, y))^2 + ('[x] u2(x, y))^2 + ('[y] u2(x, y))^2)
     - f1(x, y) u1(x, y) - f2(x, y) u2(x, y))
  st div(u)(x, y) = 0
  where
    u1(x, y) = xi(x) xi(y) v(x, y)[0]
    u2(x, y) = xi(x) xi(y) v(x, y)[1]
    u(x, y) = [u1(x, y), u2(x, y)]
stokes via newton disc v: cheb(6, 6)
""")
    w = p.run("stokes")
    assert w.converged and w.violation <= 1e-9
    u1, u2 = w.fn("u1"), w.fn("u2")                 # where-locals, from the witness
    xi = lambda t: t * (1 - t)
    dxi = lambda t: 1 - 2 * t
    us1 = lambda x, y: xi(x) ** 2 * 2 * xi(y) * dxi(y)
    us2 = lambda x, y: -2 * xi(x) * dxi(x) * xi(y) ** 2
    for (x, y) in [(0.3, 0.7), (0.5, 0.25), (0.8, 0.5)]:
        assert abs(float(u1(x, y)) - us1(x, y)) < 1e-10
        assert abs(float(u2(x, y)) - us2(x, y)) < 1e-10


def test_witness_fn_grid_evaluation():
    p = Program("""
fit = @[u: (R, R) -> R]
  int[x: 0..1, y: 0..1] (u(x, y) - x * (1 - x) * y)^2
  where s(x, y) = u(x, y)^2
fit via newton disc u: cheb(5, 5)
""")
    w = p.run("fit")
    s = w.fn("s", grid=True)
    X, Y = np.meshgrid(np.linspace(0, 1, 6), np.linspace(0, 1, 6), indexing="ij")
    np.testing.assert_allclose(np.asarray(s(X, Y)), (X * (1 - X) * Y) ** 2, atol=1e-8)


def test_program_fn_grid_evaluation():
    # x (1 - x) juxtaposes two arrays as matrices; grid=True evaluates
    # elementwise instead, which is what plotting needs
    p = Program("g(x, y) = x (1 - x) + y")
    g = p.fn("g", grid=True)
    X = np.linspace(0, 1, 7)
    np.testing.assert_allclose(np.asarray(g(X, 2.0)), X * (1 - X) + 2.0, atol=1e-12)


def test_constraint_with_free_names_and_no_function_unknown_is_an_error():
    with pytest.raises(SelError, match="free names"):
        Program("f = @[w: [2]] ||w||^2 st w[0] + q = 1").run("f")
