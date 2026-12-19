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

@pytest.mark.parametrize("src", [
    "bad = ^[u: [3]] +[i] u[i] - 10.0 * ||u||^2",   # trailing penalty
    "bad = @[w: [3]] +[i] (w[i] - 1)^2 + 0.1 * w[0]^2",
    "bad = @[w: [3]] +[i] (w[i] - 1)^2 + +[i] 0.1 * w[i]^2",
    "bad = +[i] u[i] + v[i]",               # even when every term uses i
    "bad = *[i] u[i] + 1.0",                # products multiply it in too
    "bad = int[t: 0..3] t^2 + 10.0",        # and integrals, by |domain|
])
def test_reduction_across_additive_is_an_error(src):
    # the binder decision (17 Dec 2026): a sum, product or integral
    # multiplies a trailing penalty by the term count or domain size --
    # the silent-wrong-answer trap -- so the ambiguous form refuses
    # instead of guessing. This is the migration release; 1.1.0 flips
    # these binders to stop at a top-level '+'/'-'.
    with pytest.raises(Exception, match="reaches across"):
        parse(src)


@pytest.mark.parametrize("src", [
    "ok = (+[i] u[i]) - 10.0 * ||u||^2",     # parenthesized reduction
    "ok = +[i] (u[i] + v[i])",               # body written as one group
    "ok = +[j: 0..2] (j + 1)",               # body written as one group
    "ok = +[i] u[i]^2",
    # the shift property: a trailing constant commutes out of an
    # average or a selection EXACTLY, so these binders keep their
    # greedy bodies and no quiet change of meaning is possible
    "ok = E[x ~ U(1, 3)] x + 10.0",
    "ok = _[c] u[c] + 10.0",
    "ok = ^[c] u[c] + 10.0",
    "ok = lse[c] u[c] + 10.0",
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

@pytest.mark.slow  # retraces the nested KKT solve per outer iterate: minutes of
# compile time on CI hardware (bug report 2's performance note); run with -m slow
def test_implicit_differentiation_through_equality_constraints():
    # -k u'' = 16 with u(0) = u(1) = 0 gives u(t) = (8/k) t (1 - t), so
    # u(0.5) = 2/k and the identified stiffness is exactly 4
    p = Program("""
sim(k) = @[u: R -> R] int[t: 0..1] (0.5 * k * u'(t)^2 - 16 * u(t))
         st u(0) = 0, u(1) = 0
sim via newton disc u: cheb(8)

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


# ---------------------------------------------------------------- map / par

def test_map_lifts_a_function_over_rows():
    X = np.arange(12.0).reshape(4, 3)
    s = np.array([1.0, -1.0, 2.0])
    p = Program("""
g = map(\\x. s . x)
y = g X
h = map (\\x. 2 * x) X
""", data={"X": X, "s": s})
    np.testing.assert_allclose(np.asarray(p.eval("y")), X @ s)
    np.testing.assert_allclose(np.asarray(p.eval("h")), 2 * X)


def test_map_module_trains_to_least_squares():
    r = np.random.default_rng(0)
    X = r.normal(size=(30, 3))
    y = X @ np.array([1.0, -2.0, 0.5]) + 0.7
    p = Program("""
lin(n, m) ? W[m, n], b[m] = \\x. W x + b
g = map(lin(3, 1))
fit = @ ||y - flat(g X)||^2
fit via lbfgs
""", data={"X": X, "y": y})
    w = p.run("fit")
    ref = np.linalg.lstsq(np.c_[X, np.ones(30)], y, rcond=None)[0]
    got = np.r_[np.ravel(w.values["lin0.W"]), np.ravel(w.values["lin0.b"])]
    np.testing.assert_allclose(got, ref, atol=1e-6)


def test_par_makes_fresh_parallel_copies():
    p = Program("""
lin(n, m) ? W[m, n], b[m] = \\x. W x + b
g = par(2, lin(3, 2))
fit = @ ||g x - t||^2
fit via lbfgs
""", data={"x": np.array([1.0, 2.0, 3.0]), "t": np.array([1.0, 2.0, 3.0, 4.0])})
    w = p.run("fit")
    assert {"lin0.W", "lin0.b", "lin1.W", "lin1.b"} <= set(w.values)
    assert w.objective < 1e-12


def test_par_compiles(tmp_path):
    import importlib.util

    from sel.compiler import compile_source
    x, t = np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0, 4.0])
    src = """
lin(n, m) ? W[m, n], b[m] = \\x. W x + b
g = par(2, lin(3, 2))
fit = @ ||g x - t||^2
fit via lbfgs
"""
    out = tmp_path / "par_c.py"
    out.write_text(compile_source(src, {"x": x, "t": t}, name="par_c", strict=True))
    spec = importlib.util.spec_from_file_location("par_c", out)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    ns = m.program(x=x, t=t)
    _, info = ns.fit_solve()
    assert info["objective"] < 1e-12


# ------------------------------------------------- the derivative-binder trap

def test_derivative_over_additive_body_warns():
    # '[z] f(z) + g(z) differentiates the WHOLE sum; residuals written that
    # way collapse to constants with zero gradient (the Maxwell session, and
    # again in tline). For a derivative the span is suspect even when every
    # term mentions the variable, which the reduction heuristic would excuse.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        parse("u(x) = x^2\nr = '[x] u(x) + u(x)")
        msgs = [str(x.message) for x in w
                if issubclass(x.category, SelWarning)]
        assert len(msgs) == 1 and "differentiated" in msgs[0]


@pytest.mark.parametrize("src", [
    "u(x) = x^2\nr = ('[x] u(x)) + u(x)",   # the term is explicit
    "u(x) = x^2\nr = '[x] (u(x) + u(x))",   # the sum is explicit
    "u(x) = x^2\nr = '[x] u(x)",            # single term
    "u(x) = x^2\nr = '[x] 2 * u(x)",        # multiplicative body
])
def test_no_warning_for_clear_derivatives(src):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        parse(src)
        assert not any(issubclass(x.category, SelWarning) for x in w)


def test_implicit_sum_wrapping_a_call_warns():
    """Live-fire (KAN/MLP report): H[r, j] = relu(X[r, i] W[j, i] + c[j])
    sums i around the WHOLE relu call -- a sum of relus. Legal, but it
    reads like a contraction inside the argument, so it warns with the
    rewrite, like the parser does for explicit reductions."""
    import warnings

    import sel
    from sel.parser import SelWarning

    src = (
        "X[r: 0..3, i: 0..1] = 0.1 * (r + 1) * (i + 1)\n"
        "W[j: 0..2, i: 0..1] = 1.0\n"
        "c[j: 0..2] = 1.0\n"
        "f(q) = sum(H) + 0 q\n"
        "  where H[r, j] = relu(X[r, i] W[j, i] + c[j])\n"
        "ans = f(0.0)\n"
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        p = sel.Program(src)
        v = float(p.ev.value(p.eval("ans")))
    assert abs(v - 33.0) < 1e-9           # sum of relus: the documented reading
    msgs = [str(w.message) for w in rec if isinstance(w.message, SelWarning)]
    assert any("summed around the whole call" in m for m in msgs)


def test_parenthesized_contraction_inside_a_call_does_not_warn():
    import warnings

    import sel
    from sel.parser import SelWarning

    src = (
        "X[r: 0..3, i: 0..1] = 0.1 * (r + 1) * (i + 1)\n"
        "W[j: 0..2, i: 0..1] = 1.0\n"
        "c[j: 0..2] = 1.0\n"
        "f(q) = sum(H) + 0 q\n"
        "  where H[r, j] = relu((+[i: 0..1] X[r, i] * W[j, i]) + c[j])\n"
        "ans = f(0.0)\n"
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        p = sel.Program(src)
        v = float(p.ev.value(p.eval("ans")))
    assert abs(v - 21.0) < 1e-9           # relu of the contraction
    msgs = [str(w.message) for w in rec if isinstance(w.message, SelWarning)]
    assert not any("summed around the whole call" in m for m in msgs)


def test_sel29_al_multiplier_estimate_keeps_a_seeded_eigenmode():
    # SEL-29: with lam = 0 and rho = 10, any norm-constrained solve whose
    # objective at the solution exceeds rho collapsed to u = 0 (a stationary
    # point of the subproblem for EVERY multiplier) or basin-hopped. The
    # least-squares multiplier estimate at a seeded start keeps the second
    # string eigenmode (objective 2 pi^2 ~ 19.7) where it was seeded.
    import numpy as np
    from numpy.polynomial import chebyshev as Ch
    import sel

    src = """
rho(x) = 1.0
bubble(v) = \\x. x * (1.0 - x) * v(x)
du(f) = \\x. '[x] f(x)
m1 = @[v1: R -> R] int[x: 0..1] 0.5 * du(bubble(v1))(x)^2
  st int[x: 0..1] rho(x) * bubble(v1)(x)^2 = 1
m1 via newton disc v1: cheb(28) quad 40
m2 = @[v2: R -> R] int[x: 0..1] 0.5 * du(bubble(v2))(x)^2
  st int[x: 0..1] rho(x) * bubble(v2)(x)^2 = 1,
     int[x: 0..1] rho(x) * bubble(v2)(x) * bubble(v1)(x) = 0
m2 via newton disc v2: cheb(28) quad 40
"""

    def seed(k):
        return Ch.chebinterpolate(
            lambda s: np.sqrt(2) * np.sin(k * np.pi * (s + 1) / 2)
            / np.maximum((s + 1) / 2 * (1 - (s + 1) / 2), 1e-9), 27)

    p = sel.Program(src)
    w1 = p.run("m1", start={"v1": seed(1)})
    w2 = p.run("m2", start={"v2": seed(2)})
    assert w1.converged and w2.converged
    assert abs(np.sqrt(2 * float(w1.objective)) - np.pi) < 1e-6
    assert abs(np.sqrt(2 * float(w2.objective)) - 2 * np.pi) < 1e-6


def test_f50_a_seeded_saddle_is_escaped_not_certified():
    # F50: the SEL-29 multiplier estimate makes a saddle start stationary
    # for the first subproblem, so the solve certified it after zero
    # iterations. The verdict now checks curvature on the constraint
    # tangent space and walks out: m1 seeded with the SECOND mode's shape
    # must land on the first eigenvalue, pi^2/2, not stay at 2 pi^2.
    import numpy as np
    from numpy.polynomial import chebyshev as Ch
    import sel

    src = """
rho(x) = 1.0
bubble(v) = \\x. x * (1.0 - x) * v(x)
du(f) = \\x. '[x] f(x)
m1 = @[v1: R -> R] int[x: 0..1] 0.5 * du(bubble(v1))(x)^2
  st int[x: 0..1] rho(x) * bubble(v1)(x)^2 = 1
m1 via newton disc v1: cheb(28) quad 40
"""

    def seed(k):
        return Ch.chebinterpolate(
            lambda s: np.sqrt(2) * np.sin(k * np.pi * (s + 1) / 2)
            / np.maximum((s + 1) / 2 * (1 - (s + 1) / 2), 1e-9), 27)

    p = sel.Program(src)
    for via in ("newton disc v1: cheb(28) quad 40",
                "lbfgs disc v1: cheb(28) quad 40"):
        w = p.run("m1", start={"v1": seed(2)}, via=via)
        assert w.converged is True
        assert abs(float(w.objective) - np.pi ** 2 / 2) < 1e-4, (via, float(w.objective))


def test_a_symmetric_minimum_is_not_a_saddle():
    # a 90-point Thomson solve reached a true local minimum (93 zero
    # modes: one per point radius, three rotations; next eigenvalue
    # +1.26) but was branded a saddle: the symmetry modes sit near
    # -2e-8 RELATIVE in floating point, past the old -1e-8 confident-
    # saddle line. The same mechanism at N=12 (icosahedron, 15 zero
    # modes), fast enough for CI: the verdict must be converged.
    import numpy as np

    P0 = np.random.default_rng(7).normal(size=(12, 3))
    src = """
th = @[P: [12, 3]] +[i] +[j] ((1 - (i = j)) / sqrt(d2(i, j) + (i = j)))
  where nh(i) = P[i] / ||P[i]||
        d2(i, j) = ||nh(i) - nh(j)||^2
th via lbfgs(2000) start P: P0
"""
    import sel

    w = sel.Program(src, data={"P0": P0}).run("th")
    assert w.converged, w.note
    assert "saddle" not in (w.note or "")
    # the icosahedron: all 30 nearest-neighbour chords equal
    P = np.asarray(sel.Program(src, data={"P0": P0}).run("th").values["P"])
    X = P / np.linalg.norm(P, axis=1, keepdims=True)
    d = np.linalg.norm(X[:, None] - X[None, :], axis=-1)
    near = np.sort(d, axis=1)[:, 1:6]          # five nearest neighbours each
    assert near.std() < 1e-4


def test_a_true_saddle_is_still_a_saddle():
    import numpy as np

    import sel

    src = """
bad = @[x: [2]] x[0]^2 - x[1]^2
bad via newton
"""
    w = Program(src).run("bad")
    assert not w.converged


def test_f50_an_inactive_inequality_does_not_disable_the_saddle_check():
    # review F50 (remainder): adding a never-active inequality skipped the
    # curvature check along the constraints, so the seeded saddle was
    # certified after zero iterations again
    import numpy as np
    from numpy.polynomial import chebyshev as Ch
    import sel

    src = """
rho(x) = 1.0
bubble(v) = \\x. x * (1.0 - x) * v(x)
du(f) = \\x. '[x] f(x)
m1 = @[v1: R -> R] int[x: 0..1] 0.5 * du(bubble(v1))(x)^2
  st int[x: 0..1] rho(x) * bubble(v1)(x)^2 = 1,
     v1(0.5) <= 100.0
m1 via lbfgs disc v1: cheb(28) quad 40
"""

    def seed(k):
        return Ch.chebinterpolate(
            lambda s: np.sqrt(2) * np.sin(k * np.pi * (s + 1) / 2)
            / np.maximum((s + 1) / 2 * (1 - (s + 1) / 2), 1e-9), 27)

    w = Program(src).run("m1", start={"v1": seed(2)})
    assert w.converged is True
    assert abs(np.sqrt(2 * float(w.objective)) - np.pi) < 1e-6


def test_f59_a_quartic_cupped_saddle_is_not_converged():
    # review F59: negative curvature in the directional-probe band whose
    # escape valley turns UP again within the probe's two fixed steps read
    # as converged; smaller probe scales catch the fall
    import sel
    src = ("b = @[x: [2]] 1000.0*(1e6*(x[0]+x[1])^2 - (x[0]-x[1])^2 "
           "+ 100*(x[0]-x[1])^4)\nb via newton")
    w = Program(src).run("b")
    assert w.converged is False
    assert "saddle" in w.note or "falls" in w.note


def test_a_constrained_saddle_is_escaped_from_a_cold_start():
    # Exploration report (17 Dec 2026): the Euler elastica's straight rod
    # satisfies the length constraint and the first-order conditions at
    # every load, and above lambda_c = pi^2 it is a constrained saddle --
    # yet a cold zero start parked there and certified it, because the
    # tangent-space curvature check only ran when the multiplier estimate
    # had run (which needs a seeded start). The check now runs on every
    # converged constrained solve; the cold start must land strictly
    # below the straight rod's energy E = lam.
    src = """
lam = 10.5
elastica = @[th: R -> R]
  int[s: 0.0..1.0] (0.5 * thp(s)^2 + lam * cos(th(s)))
  st int[s: 0.0..1.0] sin(th(s)) = 0.0
  where thp(s) = '[s] th(s)
elastica via newton disc th: cheb(20) quad 48
"""
    w = Program(src).run("elastica")
    assert w.converged
    assert float(w.objective) < 10.5 - 1e-2   # buckled branch, 10.4616
    # below the critical load the straight rod IS the minimum: the check
    # must not evict it
    w4 = Program(src).edit(lam="lam = 4.0").run("elastica")
    assert w4.converged
    assert abs(float(w4.objective) - 4.0) < 1e-6


def test_an_aliased_integral_on_a_failed_solve_names_the_quadrature():
    # field report (17 Dec 2026), Goldschmidt catenoid: past the existence
    # limit the optimizer squeezes razor-thin boundary layers between the
    # quadrature nodes and the reported area collapses BELOW the two-disk
    # lower bound 2*pi. The verdict was already honest (not converged),
    # but the re-quadrature check only ran on converged solves, so the
    # bogus number went unexplained. It now runs on failed solves too,
    # and a nan at the doubled rule counts as the same evidence.
    src = """
H = 1.5
catenoid = @[v: R -> R]
  int[t: -1.0..1.0] (2.0 * pi * r(t) * sqrt((H / 2.0)^2 + rp(t)^2))
  where r(t)  = exp(-log(1.0 + exp(v(t))) * (1.0 - t^2))
        rp(t) = '[t] r(t)
catenoid via lbfgs(600) >> newton disc v: cheb(28) quad 64
"""
    w = Program(src).run("catenoid")
    assert not w.converged
    assert "under-resolved" in (w.note or "")
    # a healthy separation still converges with no quadrature complaint
    w2 = Program(src.replace("H = 1.5", "H = 1.0")).run("catenoid")
    assert w2.converged
    assert "under-resolved" not in (w2.note or "")


def test_a_via_line_start_takes_a_defined_function():
    """start u: g with g a defined function projects g onto u's Chebyshev
    discretisation (1-D and tensor-product), so a program can carry its
    own seed the way elastica carries its data. Before, this crashed
    with float(Closure)."""
    src = """
g(x) = sin(pi x) + 0.3
h = @[u: R -> R] int[x: 0..1] ((u'(x))^2 + 20 (u(x)^2 - 1)^2)
  st int[x: 0..1] u(x)^2 = 0.5
h via newton disc u: cheb(16) start u: g
"""
    w = Program(src).run("h")
    assert w.converged, w.note

    src2 = """
g2(x, y) = sin(pi x) cos(pi y / 2)
fit = @[u: (R, R) -> R] int[x: 0..1, y: 0..1] (u(x, y) - g2(x, y))^2
fit via newton disc u: cheb(10, 10) quad 14 start u: g2
"""
    w2 = Program(src2).run("fit")
    assert w2.converged
    import numpy as np
    u = w2.fn("u")
    exact = np.sin(np.pi * 0.3) * np.cos(np.pi * 0.35)
    assert abs(float(u(0.3, 0.7)) - exact) < 1e-6


def test_a_two_variable_function_start_survives_juxtaposition():
    """F71: the projection used to evaluate the seed on the whole node
    grid at once, and on a square grid sel reads g(x, y) = x y as a
    MATRIX product -- right shape, wrong values, silently. The objective
    here is multimodal on purpose: the start is the exact answer, so a
    correct projection certifies at zero and a corrupted one cannot."""
    src = """
g(x, y) = x y
fit = @[u: (R, R) -> R] int[x: 0..1, y: 0..1]
  ((u(x, y) - x*y)^2 * ((u(x, y) - 3)^2 + 0.1))
fit via newton disc u: cheb(8, 8) quad 12 start u: g
"""
    w = Program(src).run("fit")
    assert w.converged, w.note
    assert float(w.objective) < 1e-10
    u = w.fn("u")
    assert abs(float(u(0.3, 0.7)) - 0.21) < 1e-6


def test_a_nested_reduction_trap_is_caught_through_every_factor_shape():
    """F62: the factor in front of a swallowed reduction can be written
    with *, by juxtaposition, or as a power; all three are the same trap
    and all three must be the same error. An additive the writer closed
    with ')' is explicit grouping, not a trap, whichever operator sits
    outside the parens."""
    import pytest
    trap = r"ends in a reduction that reaches across"
    for factor in ("1.0 ", "1.0*", "2.0^"):
        src = (f"a = @[w: [1]] +[i: 0..2] {factor}_[j: 0..1] "
               "(w[0]-3-j)^2 + 10.0*w[0]^2\na via newton")
        with pytest.raises(Exception, match=trap):
            Program(src).run("a")
    # explicit parens keep the trailing term inside, on purpose
    for src, want in [
        ("a = @[w: [1]] +[i: 0..2] 2*(_[j: 0..1] (w[0]-3-j)^2 + 1.0)\n"
         "a via newton", 6.0),
        ("a = @[w: [1]] (+[i: 0..2] (_[j: 0..1] (w[0]-3-j)^2 + 1.0))/2\n"
         "a via newton", 1.5),
    ]:
        w = Program(src).run("a")
        assert abs(float(w.objective) - want) < 1e-8, (src, float(w.objective))


def test_a_constrained_saddle_is_refused_even_behind_a_bound_or_retry():
    """F65: a solve held only by a simple bound goes straight to L-BFGS-B,
    whose projected gradient test cannot see curvature; and the nudged
    retry after a detected saddle used to skip the check itself. Both
    must land on the true minimum, not report the saddle as converged."""
    w = Program("e = @[x:[2]] x[0]^2 - x[1]^2 + 0.3*x[1]^4 st x[1] <= 5.0\n"
                "e via lbfgs").run("e")
    assert w.converged, w.note
    assert abs(float(w.objective) + 0.8333333) < 1e-4
    src = ("e = @[x:[3]] x[0]^2 - x[1]^2 + 0.3*x[1]^4 - 0.5*x[2]^2 "
           "+ 0.3*x[2]^4 st x[0]+x[1] <= 5.0\ne via {m}")
    for m in ("newton", "lbfgs"):
        w = Program(src.format(m=m)).run("e")
        assert w.converged, (m, w.note)
        assert abs(float(w.objective) + 1.0416667) < 1e-4, (m, float(w.objective))


def test_an_unbounded_constrained_solve_is_not_converged():
    """F67: the relative gradient test calls any gradient small once |f|
    has run off to 1e308; the runaway test guards every constrained
    verdict now, as it always did for newton."""
    w = Program("e = @[x:[2]] x[0]^2 - x[1]^2 st x[0] = 0.0\n"
                "e via lbfgs start x: [0.0, 0.5]").run("e")
    assert not w.converged
    assert "unbounded" in (w.note or "") or "ran away" in (w.note or "")


def test_a_converged_constrained_verdict_is_feasible():
    """F64: converged means feasible too -- the violation tolerance is
    applied on both verdict paths, and feasibility is restored after the
    polish rather than silently waived."""
    w = Program("e = @[x:[2]] 0-(x[0]^2+x[1]^2) st x[0]+x[1] <= 2.0, "
                "x[0]-x[1] = 0.0\ne via lbfgs start x: [0.5, 0.5]").run("e")
    assert w.converged, w.note
    assert float(w.violation) <= 1e-6
    assert abs(float(w.objective) + 2.0) < 1e-3


def test_an_equation_verdict_reaches_through_a_program_level_helper():
    # blow-up ladder report (17 Dec 2026): a selection whose whole body is
    # one call to a helper holding the residual integral got no equation
    # verdict at all, so a stationary point at residual 7 read as a bare
    # "converged"; the helper is opened like a where-lambda (F57)
    base = """
L = 3.0
A = 1.2
res(v, lam) = int[y: 0.0..L] (Fpp(y) - 0.5 * y * Fp(y) - lam * F(y) + F(y)^3)^2
  where F(y)  = (1.0 - (y / L)^2) * (A + y^2 * v(y))
        Fp(y) = '[y] F(y)
        Fpp(y)= '[y] Fp(y)
"""
    # no mode near lam = 15 at this resolution: best fit only
    w = Program(base + "lam0 = 15.0\nscan = @[vs: R -> R] res(vs, lam0)\n"
                    "scan via newton disc vs: cheb(28) quad 40\n").run("scan")
    assert w.converged
    assert len(w.residuals) == 1
    rms, scale, ok, dom = w.residuals[0]
    assert ok is False and rms > 0.1 * scale
    assert "NOT satisfied (best fit only)" in w.note

    # the hollow-core eigenvalue: a genuine mode, and the verdict says so
    w2 = Program(base + "lam0 = 2.44886\nscan = @[vs: R -> R] res(vs, lam0)\n"
                     "scan via newton disc vs: cheb(28) quad 40\n").run("scan")
    assert w2.converged
    rms2, scale2, ok2, _ = w2.residuals[0]
    assert ok2 is True and rms2 <= 1e-3 * scale2
    assert "-- satisfied" in w2.note


def test_a_group_around_the_whole_outer_sum_does_not_silence_the_refusal():
    """F78: the ')' that exculpates a swallowed additive (F62) must match
    a '(' opened inside the enclosing reduction's body. A group around
    the WHOLE outer sum -- bare, scaled, divided, or as a call argument
    -- leaves the trap intact and must still refuse."""
    shapes = ["({})", "2*({})", "({})/2", "exp({})", "+[k: 0..1] ({})"]
    inner = "+[i: 0..2] 1.0*_[j: 0..1] (w[0]-3-j)^2 + 10.0*w[0]^2"
    for shape in shapes:
        src = f"a = @[w: [1]] {shape.format(inner)}\na via newton"
        with pytest.raises(Exception, match="reaches across"):
            Program(src).run("a")
    # the explicit inner grouping stays accepted (F62)
    ok = Program("a = @[w: [1]] +[i: 0..2] 2*(_[j: 0..1] (w[0]-3-j)^2 + 1.0)"
                 "\na via newton").run("a")
    assert abs(float(ok.objective) - 6.0) < 1e-6


def test_the_saddle_check_judges_the_final_resolve_too():
    """F81: the bounds saddle check re-solves up to three times; a retry
    that reaches the minimum must not be called a saddle just because it
    was the last one."""
    src = ("e = @[x:[3]] 0.3*x[0]^4 - x[0]^2 + 0.3*x[1]^4 - 0.9*x[1]^2 "
           "+ 0.3*x[2]^4 - 0.8*x[2]^2 st x[0] <= 5.0\ne via lbfgs")
    w = Program(src).run("e")
    assert w.converged, w.note
    assert abs(float(w.objective) - (-2.0417)) < 1e-3


def test_a_large_answer_with_a_zero_gradient_is_not_a_runaway():
    """F82: the runaway test refuses on size alone; a correct constrained
    minimum at x = 2e6 with an absolute gradient of zero is simply done.
    The F67 refusal (objective diving past any scale) must survive."""
    w = Program("e = @[x:[2]] (x[0]-2000000.0)^2 + (x[1]-1.0)^2 "
                "st x[0] >= 0.0\ne via newton").run("e")
    assert w.converged and float(w.objective) < 1e-6
    w2 = Program("e = @[x:[2]] x[0]^2 - x[1]^2 st x[0] = 0.0\n"
                 "e via lbfgs start x: [0.0,0.5]").run("e")
    assert not w2.converged


def test_the_equation_verdict_never_judges_a_captured_substitution():
    """F84: opening a helper by plain substitution can capture -- the
    caller's unknown sharing the helper's integration variable means the
    verdict would judge a DIFFERENT equation. Give no verdict instead;
    and the helper's own where-constants travel with its body, never a
    program-level name-twin."""
    w = Program("res(a) = int[x: 0..1] (a*x - x)^2\n"
                "e = @[x: R] res(x)\ne via newton").run("e")
    assert w.residuals == []
    # the same helper under a non-colliding name is still judged
    w2 = Program("res(a) = int[x: 0..1] (a*x - x)^2\n"
                 "e = @[u: R] res(u)\ne via newton").run("e")
    assert len(w2.residuals) == 1
    # the helper's k = 2*c, not the program's k = 100
    w3 = Program("k = 100.0\n"
                 "res(c) = int[x: 0..1] (2.0*x - k)^2 where k = 2.0*c\n"
                 "e = @[u: R] res(u)\ne via newton").run("e")
    rms, scale, ok, _ = w3.residuals[0]
    assert abs(rms - 0.57735) < 1e-3 and ok is False


def test_the_helper_free_names_mean_the_program_scope():
    """F84, second round: a free name of the helper means the program's
    binding even when the caller's unknown shares it -- res's x is 4.0,
    not the selection's x. Both directions, or the verdict flips."""
    w = Program("x = 4.0\nres(a) = int[y: 0..1] (a^2 - x)^2\n"
                "e = @[x: R] res(x)\ne via newton start x: 1.0").run("e")
    assert len(w.residuals) == 1 and w.residuals[0][2] is True, w.residuals
    # the reverse: constrained away from the root, judged by the
    # program's x = 2.0, the equation is NOT satisfied at x = 3
    w2 = Program("x = 2.0\nres(a) = int[y: 0..1] (a - x)^2\n"
                 "e = @[x: R] res(x) st x >= 3.0\n"
                 "e via newton start x: 4.0").run("e")
    assert len(w2.residuals) == 1 and w2.residuals[0][2] is False, w2.residuals
    assert abs(w2.residuals[0][0] - 1.0) < 1e-6
    # a shadowed free name with nothing to pin it to gives no verdict
    w3 = Program("res(a) = int[y: 0..1] (a - x)^2\n"
                 "e = @[x: R] res(x)\ne via newton", data={"x": 2.0}).run("e")
    assert all(e[2] is None for e in w3.residuals) or w3.residuals == []


def test_a_where_constant_after_the_function_that_uses_it_is_carried():
    """F84, second round: rr(y) = v(y) - k, k = 2*c lost k when it stood
    after rr in the where chain, and fell back to a program-level
    name-twin (RMS 97 on an exact solution)."""
    w = Program("k = 100.0\n"
                "res(v, c) = int[y: 0..1] (rr(y))^2 "
                "where rr(y) = v(y) - k, k = 2*c\n"
                "e = @[u: R -> R] res(u, 1.5)\n"
                "e via newton disc u: cheb(10) quad 20").run("e")
    assert len(w.residuals) == 1 and w.residuals[0][2] is True, w.residuals


def test_sweep_writes_numpy_values_as_sel_literals():
    """F85: a numpy array's str() has no commas (SEL reads numbers side
    by side as a product) and str() of a float drops digits; sweep must
    write swept constants as true SEL literals."""
    src = ("a = [1.0, 2.0]\nfit = @[x: R] +[i] (x - a[i])^2\n"
           "fit via newton")
    p = Program(src)
    s = p.sweep("fit", a=[np.array([3.0, 4.0]), np.array([3.5, -4.5])])
    xs = [float(np.asarray(s.witnesses[k]["x"])) for k in range(2)]
    assert abs(xs[0] - 3.5) < 1e-8 and abs(xs[1] - (-0.5)) < 1e-8
    s2 = p.sweep("fit", a=[np.array([0.123456789012345] * 2)])
    assert abs(float(np.asarray(s2.witnesses[0]["x"])) - 0.123456789012345) < 1e-14


def test_helper_pinning_follows_captures_and_caller_wheres():
    """F84, third round: pinning a helper's free name must recurse -- the
    pinned definition's own names can be captured by the helper's
    integration variable (x = y under int[y]) or shadowed by another
    unknown (x = 2*c with c an unknown) -- and a constant in the CALLER's
    where shadows the program for the caller only, never for the helper."""
    w = Program("y = 4.0\nx = y\nres(a) = int[y: 0..1] (a^2 - x)^2\n"
                "e = @[x: R] res(x)\ne via newton start x: 1.0").run("e")
    assert len(w.residuals) == 1 and w.residuals[0][2] is True, w.residuals
    w2 = Program("c = 2.0\nx = 2*c\n"
                 "res(a, b) = int[y: 0..1] (a^2 - x + 0*b)^2\n"
                 "e = @[x: R, c: R] res(x, c) st c = 7.0\n"
                 "e via newton start x: 1.0").run("e")
    assert len(w2.residuals) == 1 and w2.residuals[0][2] is True, w2.residuals
    w3 = Program("x = 4.0\nres(a) = int[y: 0..1] (a^2 - x)^2\n"
                 "e = @[b: R] res(b + 0*x) where x = 100.0\n"
                 "e via newton start b: 1.0").run("e")
    assert len(w3.residuals) == 1 and w3.residuals[0][2] is True, w3.residuals
