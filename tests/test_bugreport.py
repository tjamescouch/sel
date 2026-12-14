"""Regression tests for the power-user bug report: solver honesty on
non-finite values (BUG-3/4), implicit differentiation through equality
constraints (BUG-5), coupled recurrences (BUG-6), box bounds (BUG-7), the
min/max-value indexing error (BUG-1), the reduction-precedence warning
(BUG-2), and the new surface features (vector literals, explicit reduction
ranges, shaped bound binders, lse, extragradient)."""
import warnings

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from sel import Program, SelError  # noqa: E402
from sel.parser import SelWarning, parse  # noqa: E402
from sel.printer import to_ascii  # noqa: E402
from sel.solvers import lbfgs  # noqa: E402
from sel.values import Witness, _short  # noqa: E402


# ---------------------------------------------------------------- BUG-1

def test_indexing_a_max_value_names_argmax():
    p = Program("""
follower(p) = ^[z: [3]] -(+[i] (p[i] - z[i])^2)
leader = ^[p: [3]] z[0] + z[1] + z[2] where z = follower(p)
""")
    with pytest.raises(SelError, match=r"maximum VALUE.*@\+"):
        p.run("leader")


def test_argmax_propagates_the_selected_shape():
    # the @+ form of the BUG-1 reproducer typechecks and differentiates
    p = Program("""
follower(p) = @+[z: [3]] -(+[i] (p[i] - z[i])^2)
picked = z[0] + z[1] + z[2] where z = follower(q)
q = [1.0, 2.0, 3.0]
""")
    np.testing.assert_allclose(np.asarray(p.eval("picked")), 6.0, atol=1e-6)


# ---------------------------------------------------------------- BUG-2

def test_reduction_precedence_warning():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        parse("bad = ^[u: [3]] +[i] u[i] - 10.0 * ||u||^2")
        assert sum(issubclass(x.category, SelWarning) for x in w) == 1


@pytest.mark.parametrize("src", [
    "ok = (+[i] u[i]) - 10.0 * ||u||^2",     # parenthesized reduction
    "ok = +[i] u[i] + v[i]",                 # every term uses the index
    "ok = +[j: 0..2] (j + 1)",               # body written as one group
    "ok = +[i] u[i]^2",
])
def test_no_warning_for_clear_reductions(src):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        parse(src)
        assert sum(issubclass(x.category, SelWarning) for x in w) == 0


# ---------------------------------------------------------------- BUG-3

def test_line_search_rejects_overflow_cliff():
    # minimizing -exp(x) overflows to -inf along the descent direction;
    # the cliff must not be accepted as a converged optimum
    x, info = lbfgs(lambda z: -jnp.sum(jnp.exp(z)), jnp.array([1.0, 1.0]))
    assert not info["converged"]
    assert np.isfinite(float(jnp.sum(x)))


def test_multistart_excludes_non_finite_runs():
    p = Program("""
cliff = ^[u: [3]] (+[i] exp(u[i])) - 0.001 * ||u||^2
cliff via lbfgs seeds 0..3
""")
    w = p.run("cliff")
    assert np.isfinite(w.objective)
    assert "(agree)" not in repr(w)


def test_witness_spread_never_agrees_with_non_finite_starts():
    w = Witness(label="t", kind="max", values={}, value=1.0, objective=-4.37,
                violation=0.0, method="lbfgs", iterations=5, converged=True,
                grad_norm=1e-9, starts=[float("-inf"), -4.37319, -4.37319])
    assert "(agree)" not in repr(w)
    assert "non-finite" in repr(w)


# ---------------------------------------------------------------- BUG-4

def test_unbounded_objective_reports_not_converged():
    p = Program("""
unbounded = @[p: [3]] -(+[i] p[i]) st p[0] >= 0, p[1] >= 0, p[2] >= 0
unbounded via lbfgs
""")
    w = p.run("unbounded")
    assert w.converged is False
    assert w.grad_norm > 1e-3


def test_ftol_stop_far_from_stationarity_is_not_converged():
    # log-sum-exp underflows to a flat -inf plateau: scipy stops on ftol with
    # gradient ~0.7; that must not be reported as convergence
    _, info = lbfgs(lambda z: jnp.log(jnp.sum(jnp.exp(z))), jnp.array([-700.0, -700.0]))
    assert not info["converged"]
    assert "stop" in info


# ---------------------------------------------------------------- BUG-5

def test_implicit_differentiation_through_equality_constraints():
    # -k u'' = 16 with u(0) = u(1) = 0 gives u(t) = (8/k) t (1 - t), so
    # u(0.5) = 2/k and the identified stiffness is exactly 4
    p = Program("""
sim(k) = @[u: R -> R] int[t: 0..1] (0.5 * k * u'(t)^2 - 16 * u(t))
         st u(0) = 0, u(1) = 0
sim via newton disc u: cheb(16)

identify = @[k >= 0.1] (u_star(0.5) - 0.5)^2 where u_star = sim(k)
identify via lbfgs
""")
    w = p.run("identify")
    assert w.converged
    np.testing.assert_allclose(w["k"], 4.0, atol=1e-5)


def test_inner_inequality_constraints_still_blocked():
    p = Program("""
R(l) = @[w >= 0] ||y - w||^2 + l ||w||^2
tune = @[l >= 0] ||y - R(l)||^2
tune via lbfgs
""", data=dict(y=np.ones(3)))
    with pytest.raises(SelError, match="inequality constraints"):
        p.run("tune")


# ---------------------------------------------------------------- BUG-6

def test_coupled_recurrence_matches_loop():
    u = np.linspace(-1, 1, 10)
    p = Program("""
dt = 0.1
last = th[10] + om[10] where
    th[0] = 0.0,
    om[0] = 1.0,
    th[t] = th[t-1] + dt * om[t-1],
    om[t] = om[t-1] + dt * (-9.81 * sin(th[t-1]) + u[t-1])
""", data={"u": u})
    th, om, dt = 0.0, 1.0, 0.1
    for t in range(1, 11):
        th, om = th + dt * om, om + dt * (-9.81 * np.sin(th) + u[t - 1])
    np.testing.assert_allclose(np.asarray(p.eval("last")), th + om, atol=1e-12)


def test_coupled_recurrence_swingup_solves():
    p = Program("""
dt = 0.1
swingup = @[u: [10]]
            0.05 * (+[t] u[t]^2) + 50.0 * ((th[10] - pi)^2 + om[10]^2)
          where
            th[0] = 0.0,
            om[0] = 0.0,
            th[t] = th[t-1] + dt * om[t-1],
            om[t] = om[t-1] + dt * (-9.81 * sin(th[t-1]) + u[t-1])
swingup via lbfgs
""")
    w = p.run("swingup")
    assert w.converged
    assert np.isfinite(w.objective)


def test_coupled_recurrence_same_step_read_is_an_error():
    p = Program("""
bad = a[3] where
    a[0] = 1.0, b[0] = 1.0,
    a[t] = b[t] + c[t-1],
    b[t] = a[t-1],
    c[t2] = 0.1 * t2
""")
    with pytest.raises(SelError, match="earlier steps"):
        p.eval("bad")


# ---------------------------------------------------------------- BUG-7

def test_box_bounds_route_to_lbfgsb():
    p = Program("""
opt = @[p: [3]] +[i] (p[i] + 1)^2 st p[0] >= 0, p[1] >= 0, p[2] >= 0
opt via lbfgs
""")
    w = p.run("opt")
    assert w.converged
    assert "L-BFGS-B" in w.note
    np.testing.assert_allclose(w["p"], np.zeros(3), atol=1e-8)


def test_bounded_bilevel_outer_converges():
    # the BUG-7 stall: inactive box bounds on an outer selection that
    # differentiates through an inner one
    r = np.random.default_rng(0)
    X = r.normal(size=(40, 3))
    y = X @ np.array([1.0, -2.0, 0.5])
    p = Program("""
R(l) = @ ||y - X ?w||^2 + l ||w||^2
tune = @[l >= 0] ||y - X R(l)||^2
tune via lbfgs
""", data=dict(X=X, y=y))
    w = p.run("tune")
    assert w.converged
    assert w.violation <= 1e-9


# ---------------------------------------------------------------- FEAT-1

def test_vector_literals():
    p = Program("""
a = [0.5, 0.3, 0.2]
M = [[1.0, 2.0], [3.0, 4.0]]
s = a . a
""")
    np.testing.assert_allclose(np.asarray(p.eval("a")), [0.5, 0.3, 0.2])
    np.testing.assert_allclose(np.asarray(p.eval("M")), [[1, 2], [3, 4]])
    np.testing.assert_allclose(np.asarray(p.eval("s")), 0.38)


def test_explicit_reduction_ranges_are_inclusive():
    p = Program("""
a = [0.5, 0.3, 0.2]
s = +[j: 0..2] a[j] * j
free = +[j: 0..3] (j + 1)
""")
    np.testing.assert_allclose(np.asarray(p.eval("s")), 0.3 + 0.4)
    np.testing.assert_allclose(np.asarray(p.eval("free")), 10.0)


def test_explicit_range_past_the_end_is_an_error():
    p = Program("""
a = [0.5, 0.3, 0.2]
s = +[j: 0..5] a[j]
""")
    with pytest.raises(SelError, match="past the end"):
        p.eval("s")


def test_shaped_bound_binder():
    p = Program("""
a = [0.5, 0.3, 0.2]
opt = @[p: [3] >= 0] +[i] (p[i] - a[i] + 0.4)^2
""")
    w = p.run("opt")
    np.testing.assert_allclose(w["p"], [0.1, 0.0, 0.0], atol=1e-6)
    assert w.violation <= 1e-9


@pytest.mark.parametrize("src", [
    "x = [1, 2, 3]",
    "M = [[1, 2], [3, 4]]",
    "s = +[j: 0..3] a[j] * j",
    "opt = @[p: [3] >= 0] ||p||^2",
    "z = lse[i] y[i]",
])
def test_new_syntax_round_trips(src):
    tree = parse(src)
    assert parse(to_ascii(tree)) == tree


# ---------------------------------------------------------------- FEAT-2

def test_lse_reduction_is_stable():
    p = Program("""
z = [1000.0, -1000.0, 999.0]
l = lse[i] z[i]
r = lse[i: 0..2] (0 - i)
""")
    ref = np.logaddexp.reduce([1000.0, -1000.0, 999.0])
    np.testing.assert_allclose(np.asarray(p.eval("l")), ref, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(p.eval("r")),
                               np.logaddexp.reduce([0.0, -1.0, -2.0]), rtol=1e-12)


# ---------------------------------------------------------------- FEAT-3

def test_extragradient_finds_the_saddle():
    p = Program("""
game = @[x: [3]] ^[y: [3]] (+[i] (x[i] - 1)^2) - (+[i] (y[i] - 2)^2) + 0.5 * (x . y)
game via extragradient(0.1, 3000)
""")
    w = p.run("game")
    assert w.converged
    np.testing.assert_allclose(w["x"], np.full(3, 8 / 17), atol=1e-6)
    np.testing.assert_allclose(w["y"], np.full(3, 36 / 17), atol=1e-6)


# ---------------------------------------------------------------- FEAT-4

def test_small_matrices_print_inline():
    assert _short(np.eye(3)) == "[[1, 0, 0], [0, 1, 0], [0, 0, 1]]"
    assert _short(np.zeros((7, 7))) == "array(7, 7)"
