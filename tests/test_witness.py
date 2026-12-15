"""The witness tells the truth (bug report D1): second-order verdicts at the
solution, multi-start point clustering, infeasibility and divergence named.
Every check here has an analytic ground truth."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program  # noqa: E402


def run(src, name="f", **kw):
    return Program(src, **kw).run(name)


# ---------------------------------------------------------------- curvature

def test_saddle_with_a_vector_unknown_is_named_and_not_converged():
    # the origin is a saddle of p0^2 - p1^2 + p1^4/4; the minimum is -1 at (0, +-sqrt(2))
    w = run("f = @[p: [2]] p[0]^2 - p[1]^2 + p[1]^4 / 4")
    assert "saddle" in w.note
    assert w.converged is False

    w = run("f = @[p: [2]] p[0]^2 - p[1]^2 + p[1]^4 / 4\nf via lbfgs seeds 0..5")
    assert w.converged
    np.testing.assert_allclose(w.objective, -1.0, atol=1e-8)
    p = np.asarray(w["p"])
    np.testing.assert_allclose([p[0], abs(p[1])], [0.0, np.sqrt(2.0)], atol=1e-6)


def test_cubic_inflection_is_inconclusive_not_a_clean_minimum():
    w = run("f = @[x: R] x^3\nf via lbfgs")
    assert "singular" in w.note or "inconclusive" in w.note
    assert "may be a local optimum" not in w.note


def test_singular_hessian_is_named_non_unique():
    w = run("f = @[x: R, y: R] (x + y - 1)^2")
    assert w.converged
    assert "not unique" in w.note
    np.testing.assert_allclose(float(np.asarray(w["x"])) + float(np.asarray(w["y"])),
                               1.0, atol=1e-9)


def test_strict_minimum_is_a_verdict_not_a_hedge():
    w = run("f = @[x: R, y: R] (x - 1)^2 + (y + 2)^2")
    assert w.converged
    assert "strict local minimum" in w.note
    assert "may be a local optimum" not in w.note


def test_no_false_saddle_alarm_at_a_zero_start_minimum():
    w = run("f = @[p: [2]] ||p||^2")
    assert w.converged
    assert "strict local minimum" in w.note
    assert "saddle" not in w.note


def test_strict_maximum_for_argmax():
    w = run("f = @+[x: R, y: R] -(x - 1)^2 - (y + 2)^2")
    assert w.converged
    assert "strict local maximum" in w.note


# ---------------------------------------------------------------- multi-start

def test_himmelblau_reports_four_distinct_minima():
    w = run("f = @[x: R, y: R] (x^2 + y - 11)^2 + (x + y^2 - 7)^2\nf via lbfgs seeds 0..9")
    assert w.distinct == 4
    assert "(agree)" not in repr(w)
    assert "4 distinct" in repr(w)
    minima = np.array([[3.0, 2.0], [-2.805118, 3.131312],
                       [-3.779310, -3.283186], [3.584428, -1.848126]])
    got = np.array([float(np.asarray(w["x"])), float(np.asarray(w["y"]))])
    assert np.min(np.linalg.norm(minima - got, axis=1)) < 1e-4
    assert w.objective < 1e-12


def test_flat_valley_multistart_is_not_unique():
    w = run("f = @[x: R, y: R] (x + y - 1)^2\nf via lbfgs seeds 0..9")
    assert w.distinct is not None and w.distinct > 1
    assert "(agree)" not in repr(w)


def test_single_minimum_multistart_still_agrees():
    w = run("f = @[x: R, y: R] (x - 1)^2 + (y + 2)^2\nf via lbfgs seeds 0..5")
    assert w.distinct == 1
    assert "(agree)" in repr(w)


# ---------------------------------------------------------------- infeasibility, divergence

@pytest.mark.parametrize("src", [
    "f = @[x: R] x^2 st x >= 1, x <= 0",
    "f = @[x: R] x^2 st x = 1, x = 2",
    "f = @[x: R, y: R] x^2 + y^2 st x + y = 1, x + y <= 0",
])
def test_infeasible_constraints_are_named(src):
    w = run(src)
    assert w.converged is False
    assert "infeasible" in w.note


def test_divergence_is_named_unbounded():
    w = run("f = @[x: R, y: R] x - y^2")
    assert w.converged is False
    assert "unbounded below" in w.note


# ---------------------------------------------------------------- shape through sums

def test_untyped_scalars_inside_a_sum_infer():
    w = run("f = @[x, y] (x + y - 1)^2")
    np.testing.assert_allclose(float(np.asarray(w["x"])) + float(np.asarray(w["y"])),
                               1.0, atol=1e-9)


# ---------------------------------------------------------------- size test

def test_cavity_sized_function_unknown_reports_strict_minimum():
    # a convex quadratic over 144 Chebyshev coefficients: the dense eigenvalue
    # check must run at this size and return "strict"
    w = run("""
cavity = @[v: (R, R) -> R] int[x: 0..1, y: 0..1]
           (0.5 (dx(v)(x, y)^2 + dy(v)(x, y)^2) + 0.5 v(x, y)^2
            - sin(pi x) sin(pi y) v(x, y))
cavity via newton disc v: cheb(12, 12)
""", "cavity")
    assert w.converged
    assert "strict local minimum" in w.note


# ------------------------------------------- curved valleys (bug report 2)

def test_curved_valley_of_minimisers_is_not_called_a_rise():
    # every point of the unit circle minimises; the straight probe leaves the
    # valley and must not read that as the objective rising
    w = run("f = @[x: [2]] (||x||^2 - 1)^2\nf via lbfgs start x: x0",
            data={"x0": np.array([1.0, 0.3])})
    assert w.converged
    assert "rises" not in w.note
    assert "strict" not in w.note
    assert "not be unique" in w.note or "inconclusive" in w.note


def test_round_off_lifted_null_eigenvalue_is_not_strict():
    # an exact symmetry's zero eigenvalue, lifted just above tolerance by
    # assembly round-off, must not certify a strict minimum
    import jax
    import jax.numpy as jnp
    from sel.solvers import curvature_verdict
    F = lambda z: (jnp.sum(z**2) - 1.0)**2
    x = jnp.array([0.6, 0.8])
    H = np.asarray(jax.hessian(lambda z: F(z))(x)) + 2e-10 * np.eye(2)
    verdict, _ = curvature_verdict(F, x, "argmin", H=H)
    assert verdict == "flat"


def test_soft_but_genuine_minimum_still_counts():
    w = run("f = @[x: [2]] x[0]^2 + 1e-9 x[1]^2\nf via lbfgs")
    assert w.converged
    assert "strict local minimum" in w.note or "rises" in w.note
    assert "saddle" not in w.note
