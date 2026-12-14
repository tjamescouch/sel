"""v0.6: N-dimensional function unknowns, the SEL prelude, matrix-free Newton
and the quadratic default. Every check is against an independent reference:
a separable exact solution, a manufactured polynomial, or linear algebra."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program, SelError  # noqa: E402


def rng(seed):
    return np.random.default_rng(seed)


# ---------------------------------------------------------------- the prelude

def test_prelude_dx_dy_agree_with_the_gradient_binder():
    p = Program("""
f(x, y) = sin(x) * y^2
a = dx(f)(0.3, 2.0)
b = '[x] f(x, y) where x = 0.3, y = 2.0
c = dy(f)(0.3, 2.0)
""")
    np.testing.assert_allclose(np.asarray(p.eval("a")), np.cos(0.3) * 4, atol=1e-12)
    np.testing.assert_allclose(np.asarray(p.eval("a")), np.asarray(p.eval("b")), atol=1e-15)
    np.testing.assert_allclose(np.asarray(p.eval("c")), 2 * np.sin(0.3) * 2, atol=1e-12)


def test_prelude_lap_matches_hand_derivative():
    p = Program("f(x, y) = sin(x) * y^2\nl = lap(f)(0.3, 2.0)")
    np.testing.assert_allclose(np.asarray(p.eval("l")),
                               -np.sin(0.3) * 4 + 2 * np.sin(0.3), atol=1e-10)


def test_program_definitions_shadow_the_prelude():
    p = Program("dx(f) = 7\na = dx(0)")
    np.testing.assert_allclose(np.asarray(p.eval("a")), 7)


# ---------------------------------------------------------------- N-D unknowns

def test_three_variable_unknown_needs_a_disc_line():
    with pytest.raises(SelError, match="3 variables.*cheb"):
        Program("""
u3 = @[u: (R, R, R) -> R] int[x: 0..1, y: 0..1, z: 0..1] (u(x, y, z) - 1)^2
""").run("u3")


def test_three_variable_least_squares_fit():
    p = Program("""
fit3 = @[u: (R, R, R) -> R] int[x: 0..1, y: 0..1, z: 0..1] (u(x, y, z) - (x * y + z^2))^2
fit3 via newton disc u: cheb(4, 4, 4)
""")
    w = p.run("fit3")
    assert w.converged and w.objective < 1e-20
    u = w["u"]
    assert abs(float(u(0.2, 0.7, 0.1)) - 0.15) < 1e-8
    X = np.linspace(0, 1, 7)                      # elementwise grid evaluation
    np.testing.assert_allclose(np.asarray(u(X, X, X)), X * X + X ** 2, atol=1e-8)


def test_poisson_3d_matches_the_separable_exact_solution():
    # -lap u = 3 pi^2 sin(pi x) sin(pi y) sin(pi z), u = 0 on the box boundary;
    # 512 unknowns, so Newton runs matrix-free (CG on Hessian-vector products)
    p = Program("""
f(x, y, z) = 3 pi^2 sin(pi x) sin(pi y) sin(pi z)

poisson = @[w: (R, R, R) -> R]
  int[x: 0..1, y: 0..1, z: 0..1]
    (0.5 (('[x] u(x, y, z))^2 + ('[y] u(x, y, z))^2 + ('[z] u(x, y, z))^2)
     - f(x, y, z) u(x, y, z))
  where
    u(x, y, z) = x (1 - x) y (1 - y) z (1 - z) w(x, y, z)
poisson via newton disc w: cheb(8, 8, 8)
""")
    w = p.run("poisson")
    assert w.converged
    wf = w["w"]
    bub = lambda x, y, z: x * (1 - x) * y * (1 - y) * z * (1 - z)
    for (x, y, z) in [(0.5, 0.5, 0.5), (0.25, 0.5, 0.75), (0.3, 0.3, 0.3)]:
        got = bub(x, y, z) * float(wf(x, y, z))
        ref = np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)
        assert abs(got - ref) < 1e-5, (x, y, z, got, ref)


def test_biharmonic_cavity_matches_the_manufactured_solution():
    # min int 0.5 (lap psi)^2 - f psi with psi = xi(x)^2 xi(y)^2 w (clamped
    # boundary). f = lap^2 of psi* = xi(x)^2 xi(y)^2, derived by hand:
    # (xi^2)'''' = 24 and (xi^2)'' = 2 - 12t + 12t^2, so w* is exactly 1.
    p = Program("""
xi(t) = t * (1 - t)
f(x, y) = 24 xi(y)^2 + 2 (2 - 12 x + 12 x^2) (2 - 12 y + 12 y^2) + 24 xi(x)^2

cavity = @[w: (R, R) -> R]
  int[x: 0..1, y: 0..1] (0.5 (lap(psi)(x, y))^2 - f(x, y) psi(x, y))
  where psi(x, y) = xi(x)^2 xi(y)^2 w(x, y)
cavity via newton disc w: cheb(12, 12)
""")
    w = p.run("cavity")
    assert w.converged
    # the biharmonic operator is badly conditioned but positive definite: the
    # verdict must confirm a minimum (via scaling or the directional test),
    # never claim the minimiser is not unique
    assert "strict" in w.note or "rises along its softest direction" in w.note
    assert "not unique" not in w.note
    wf = w["w"]
    xs = np.linspace(0.1, 0.9, 5)
    for x in xs:
        for y in xs:
            assert abs(float(wf(x, y)) - 1.0) < 1e-6, (x, y, float(wf(x, y)))


def test_heat_equation_as_one_space_time_unknown():
    # u_t = lap u on [0,1]^2 x [0, 0.1] with u(x, y, 0) = sin(pi x) sin(pi y):
    # the separable exact solution is exp(-2 pi^2 t) sin(pi x) sin(pi y)
    p = Program("""
heat = @[w: (R, R, R) -> R]
  (int[x: 0..1, y: 0..1, t: 0..0.1]
    (('[t] u(x, y, t)) - ('[x] ('[x] u(x, y, t))) - ('[y] ('[y] u(x, y, t))))^2)
  + 10 int[x: 0..1, y: 0..1] (u(x, y, 0) - sin(pi x) sin(pi y))^2
  where
    u(x, y, t) = x (1 - x) y (1 - y) w(x, y, t)
heat via newton disc w: cheb(6, 6, 6)
""")
    w = p.run("heat")
    assert w.converged
    wf = w["w"]
    bub = lambda x, y: x * (1 - x) * y * (1 - y)
    for (x, y, t) in [(0.5, 0.5, 0.05), (0.3, 0.6, 0.1), (0.5, 0.5, 0.0)]:
        got = bub(x, y) * float(wf(x, y, t))
        ref = np.exp(-2 * np.pi ** 2 * t) * np.sin(np.pi * x) * np.sin(np.pi * y)
        assert abs(got - ref) < 2e-3, (x, y, t, got, ref)


# ---------------------------------------------------------------- solver defaults

def test_quadratic_above_the_dense_threshold_defaults_to_newton():
    r = rng(0)
    A = r.normal(size=(120, 500))
    b = A @ r.normal(size=500) * 0.1
    p = Program("fit = @[v: [500]] ||A v - b||^2 + 0.01 ||v||^2", data=dict(A=A, b=b))
    w = p.run("fit")
    assert "newton" in w.method                   # quadratic: one exact step
    assert w.converged and w.iterations <= 3
    ref = np.linalg.solve(A.T @ A + 0.01 * np.eye(500), A.T @ b)
    np.testing.assert_allclose(np.asarray(w["v"]), ref, atol=1e-8)
    # the assembled constant Hessian feeds the curvature verdict above the
    # dense threshold, and the step is the exact dense solve
    assert "strict local minimum" in w.note
    assert w.grad_norm < 1e-10


def test_non_quadratic_above_the_threshold_still_uses_lbfgs():
    r = rng(1)
    A = r.normal(size=(80, 450))
    p = Program("fit = @[v: [450]] (+[i] softplus((A v)[i])) + ||v||^2", data=dict(A=A))
    w = p.run("fit")
    assert "lbfgs" in w.method
    assert w.converged
