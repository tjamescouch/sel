"""Two-variable function unknowns: 2-D integrals, partial derivatives, and a
PDE solved against its exact solution."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program  # noqa: E402


def test_two_dimensional_integral_is_exact_on_polynomials():
    v = Program("v = int[x: 0..1, y: 0..2] x y^2").eval("v")
    np.testing.assert_allclose(v, 4.0 / 3.0, atol=1e-12)


def test_partial_derivatives_of_a_closure():
    p = Program("g(x, y) = x^2 y + sin(y)")
    np.testing.assert_allclose(p.eval("dx(g)(1, 2)"), 4.0, atol=1e-12)
    np.testing.assert_allclose(p.eval("dy(g)(1, 2)"), 1.0 + np.cos(2.0), atol=1e-12)
    np.testing.assert_allclose(p.eval("dx(dx(g))(3, 2)"), 4.0, atol=1e-12)   # 2y


def test_poisson_matches_exact_solution():
    """-(u_xx + u_yy) = 2 pi^2 sin(pi x) sin(pi y) on the unit square, u = 0
    on the boundary (enforced exactly by the bubble construction); the exact
    solution is sin(pi x) sin(pi y)."""
    src = """
ff(x, y) = 2 pp^2 sin(pp x) sin(pp y)
pois = @[v: (R, R) -> R] int[x: 0..1, y: 0..1] (dx(dx(u))(x, y) + dy(dy(u))(x, y) + ff(x, y))^2
  where u(x, y) = x (1 - x) y (1 - y) v(x, y)
pois via lsq disc v: cheb(8, 8)
"""
    p = Program(src, data=dict(pp=np.pi))
    w = p.run("pois")
    v = w["v"]                       # the solved surface, callable from Python
    xs = np.linspace(0, 1, 13)
    err = 0.0
    for x in xs:
        for y in xs:
            u = x * (1 - x) * y * (1 - y) * float(v(x, y))
            err = max(err, abs(u - np.sin(np.pi * x) * np.sin(np.pi * y)))
    assert err < 2e-4, f"max |u - exact| = {err:.2e}"
    assert w.objective < 1e-4
