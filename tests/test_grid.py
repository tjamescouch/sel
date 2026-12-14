"""Separable grid integration: N-D integrals evaluate on the tensor quadrature
grid by per-axis Chebyshev contractions when (and only when) the integrand is
pointwise in the coordinates -- verified at sampled nodes, falling back to
point evaluation otherwise. Every check here has a closed form."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program  # noqa: E402


def test_grid_integral_matches_closed_form():
    p = Program("q = int[x: 0..1, y: 0..1] (x^2 * y + sin(y))")
    got = float(np.asarray(p.eval("q")))
    ref = 1 / 6 + (1 - np.cos(1.0))
    np.testing.assert_allclose(got, ref, atol=1e-12)
    assert any(p.ev.grid_ok.values())            # the fast path was taken


def test_second_derivatives_through_the_grid_path():
    # '[x] ('[x] w) under grid axes is forward-over-forward jvp; w = x^3 y
    # gives w_xx = 6 x y and the integral over the unit square is 3/2
    p = Program("""
w(x, y) = x^3 * y
q = int[x: 0..1, y: 0..1] ('[x] ('[x] w(x, y)))
""")
    np.testing.assert_allclose(float(np.asarray(p.eval("q"))), 1.5, atol=1e-12)


def test_entangled_integrand_falls_back_and_stays_correct():
    # ||[x, y]||^2 cannot evaluate on broadcast axes (the vector literal mixes
    # grid axes), so the grid path must reject it and the point path answer
    # int int x^2 + y^2 = 2/3 must come out
    p = Program("q = int[x: 0..1, y: 0..1] ||[x, y]||^2")
    np.testing.assert_allclose(float(np.asarray(p.eval("q"))), 2 / 3, atol=1e-12)
    assert any(v is False for v in p.ev.grid_ok.values())


def test_solve_through_the_grid_path_matches_the_exact_solution():
    # 2-D Poisson with a representable solution; the solve's objective,
    # gradients and Hessian all flow through the separable evaluation
    p = Program("""
f(x, y) = 2 pi^2 sin(pi x) sin(pi y)
poisson = @[w: (R, R) -> R]
  int[x: 0..1, y: 0..1]
    (0.5 (('[x] u(x, y))^2 + ('[y] u(x, y))^2) - f(x, y) u(x, y))
  where u(x, y) = x (1 - x) y (1 - y) w(x, y)
poisson via newton disc w: cheb(8, 8)
""")
    w = p.run("poisson")
    assert w.converged
    assert any(p.ev.grid_ok.values())
    wf = w.values["w"]
    for (x, y) in [(0.5, 0.5), (0.25, 0.7)]:
        got = x * (1 - x) * y * (1 - y) * float(wf(x, y))
        assert abs(got - np.sin(np.pi * x) * np.sin(np.pi * y)) < 1e-6


def test_vector_valued_stokes_still_correct_via_fallback():
    # indexing a vector-valued unknown entangles the component axis with the
    # grid, so Stokes must fall back -- and still match the streamfunction
    p = Program("""
xi(t) = t * (1 - t)
fit = @[u: (R, R) -> R[2]]
  int[x: 0..1, y: 0..1] ((u(x, y)[0] - x * y)^2 + (u(x, y)[1] - (x - y))^2)
fit via newton disc u: cheb(4, 4)
""")
    w = p.run("fit")
    assert w.converged and w.objective < 1e-20
    np.testing.assert_allclose(np.asarray(w["u"](0.3, 0.8)), [0.24, -0.5], atol=1e-8)


def test_meshgrid_and_scattered_evaluation_agree():
    # broadcast axes, np.meshgrid arrays and flattened point lists must give
    # the same values; meshgrids take the separable path, scattered points
    # evaluate in bounded-memory blocks (bug report 4)
    p = Program("""
fit3 = @[u: (R, R, R) -> R] int[x: 0..1, y: 0..1, z: 0..1] (u(x, y, z) - (x * y + z^2))^2
fit3 via newton disc u: cheb(4, 4, 4)
""")
    u = p.run("fit3")["u"]
    G = np.linspace(0, 1, 9)
    X, Y, Z = np.meshgrid(G, G, G, indexing="ij")
    a = np.asarray(u(G[:, None, None], G[None, :, None], G[None, None, :]))
    b = np.asarray(u(X, Y, Z))
    c = np.asarray(u(X.ravel(), Y.ravel(), Z.ravel())).reshape(X.shape)
    np.testing.assert_allclose(b, a, atol=1e-14)
    np.testing.assert_allclose(c, a, atol=1e-12)
    np.testing.assert_allclose(a, X * Y + Z ** 2, atol=1e-8)
    # genuinely scattered points still evaluate pointwise
    pts = np.random.default_rng(0).uniform(0, 1, (3, 50))
    s = np.asarray(u(*pts))
    np.testing.assert_allclose(s, pts[0] * pts[1] + pts[2] ** 2, atol=1e-8)
