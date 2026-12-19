"""Equation evidence (follow-up findings report, 17 Dec 2026): an
objective that integrates squared residuals can converge to its best
COMPROMISE with the equation unsatisfied -- "converged" is true of the
minimisation and misleading for the equation. The witness now measures
each such term as an RMS over its domain, judged against the RMS size
of the residual's own terms (unit-free), and says so.
"""
import pytest

import sel

pytest.importorskip("jax")

PI = "3.14159265358979"


def test_a_solved_equation_is_reported_satisfied():
    # the report's pendulum: residual RMS ~1.5e-5 against terms ~0.86
    w = sel.Program("""
swing = @[u: R -> R] int[t: 0..10] (u''(t) + sin(u(t)))^2 st u(0) = 2, u'(0) = 0
swing via newton disc u: cheb(40)
""").run("swing")
    assert w.converged
    (rms, scale, ok, dom) = w.residuals[0]
    assert ok and rms < 1e-3 and scale > 0.1
    assert dom == "t: 0..10"
    assert "satisfied" in w.note and "NOT satisfied" not in w.note


def test_an_unsatisfiable_equation_is_reported_best_fit_only():
    # u'' + u = 0 with u(0) = 0, u(pi) = 1 has NO solution: the solver
    # finds the best compromise and used to call it just "converged"
    w = sel.Program(f"""
bad = @[u: R -> R] int[t: 0..{PI}] (u''(t) + u(t))^2
      st u(0) = 0, u({PI}) = 1
bad via newton disc u: cheb(20)
""").run("bad")
    assert w.converged                       # true of the minimisation
    (rms, scale, ok, dom) = w.residuals[0]
    assert not ok and rms > 0.1
    assert "NOT satisfied (best fit only)" in w.note


def test_energies_get_no_equation_message():
    # a Dirichlet-style energy has no reason to reach zero: an integral,
    # but not a sum of squares, so no verdict is attached
    w = sel.Program("""
energy = @[v: R -> R] int[x: 0..1] (('[x] q(x))^2 / 2 - q(x))
  where q(x) = x * (1 - x) * v(x)
energy via newton disc v: cheb(8)
""").run("energy")
    assert w.converged
    assert w.residuals == []
    assert "equation" not in w.note


def test_mixed_objectives_report_the_equation_term_alone():
    # equation + data misfit in one objective: the equation integral is
    # judged on its own, not through the combined objective number
    import numpy as np

    rng = np.random.default_rng(0)
    ts = np.linspace(0.2, 5.8, 25)
    w0 = sel.Program("""
swing = @[u: R -> R] int[t: 0..6] (u''(t) + 1.7 sin(u(t)))^2 st u(0) = 2, u'(0) = 0
swing via newton disc u: cheb(30)
""").run("swing")
    ys = np.array([float(w0.fn("u")(t)) for t in ts]) + 0.02 * rng.normal(size=25)
    w = sel.Program("""
find = @[u: R -> R, g: R] (int[t: 0..6] (u''(t) + g * sin(u(t)))^2)
                          + 10 * (+[i] ((u(ts[i]) - ys[i])^2))
find via newton disc u: cheb(30) start g: 1.0
""", data={"ts": ts, "ys": ys}).run("find")
    assert abs(float(w.values["g"]) - 1.7) < 0.1
    assert len(w.residuals) == 1             # the +[i] data term is not an equation
    (rms, scale, ok, dom) = w.residuals[0]
    # a data term bends the solution away from the equation on purpose:
    # the number is reported, but no verdict is attached
    assert ok is None and dom == "t: 0..6" and rms < 0.1
    assert "equation residual" in w.note and "satisfied" not in w.note


def test_a_where_definition_is_opened_before_judging():
    # review F57: a residual hidden behind r(x) = u'(x) + u(x) must not be
    # compared with itself (ratio 1, verdict always NOT satisfied)
    w = sel.Program("""
e = @[u: R -> R] int[x: 0..1] (r(x))^2 st u(0) = 1 where r(x) = u'(x) + u(x)
e via newton disc u: cheb(12)
""").run("e")
    (rms, scale, ok, dom) = w.residuals[0]
    assert ok is True and rms < 1e-6 and scale > 0.1


def test_a_constant_factor_does_not_hide_the_terms():
    w = sel.Program("""
e = @[u: R -> R] int[x: 0..1] (2*(u'(x) + u(x)))^2 st u(0) = 1
e via newton disc u: cheb(12)
""").run("e")
    assert w.residuals[0][2] is True


def test_a_single_square_energy_is_silent():
    # (u'(x))^2 is a square but has one term: no independent scale exists,
    # so no verdict and no message
    w = sel.Program("""
e = @[u: R -> R] int[x: 0..1] (u'(x))^2 st u(0) = 0, u(1) = 1
e via newton disc u: cheb(12)
""").run("e")
    assert w.residuals == [] and "satisfied" not in (w.note or "")


def test_subtracting_a_square_is_not_a_residual():
    w = sel.Program("""
e = @[u: R -> R] (int[x: 0..1] ((u'(x))^2 - (u(x))^2)) st u(0) = 0, u(1) = 1
e via newton disc u: cheb(12)
""").run("e")
    assert w.residuals == [] and "satisfied" not in (w.note or "")


def test_helper_free_function_means_the_programs_not_the_callers():
    """F84, fourth round: constants in the caller's where were already
    pinned, functions were not -- the helper's free f inlined to the
    CALLER's where-function, so the verdict was computed for a
    different equation, wrongly satisfied in one direction and wrongly
    NOT satisfied in the other."""
    w = sel.Program("""f(t) = t
res(a) = int[y: 0..1] ((a*f(y) - 4.0)^2)
e = @[b: R] res(b) where f(t) = 2.0/3.0
e via newton start b: 1.0""").run("e")
    assert w.residuals and w.residuals[0][2] is False, w.residuals

    w2 = sel.Program("""f(t) = 1.0
res(a) = int[y: 0..1] ((a*f(y) - 4.0)^2)
e = @[b: R] res(b) where f(t) = 100.0
e via newton start b: 1.0""").run("e")
    assert w2.residuals and w2.residuals[0][2] is True, w2.residuals


START = "\ne via newton start b: 1.0\n"


@pytest.mark.parametrize("src,satisfied", [
    # the helper's own f, not the caller's
    ("res(a) = int[y: 0..1] (a*f(y) - 4.0)^2 where f(t) = 1.0\n"
     "e = @[b: R] res(b) where f(t) = 100.0", True),
    # the program's y inside its f, not the y the helper integrates over
    ("y = 5.0\nf(t) = y\nres(a) = int[y: 0..1] (a*f(y) - 4.0)^2\n"
     "e = @[b: R] res(b) where f(t) = 2.0", True),
    ("y = 5.0\nf(t) = y\nres(a) = int[y: 0..1] (a*f(y) - 4.0*y)^2\n"
     "e = @[b: R] res(b) where f(t) = y", False),
    # the same capture through an argument
    ("y = 5.0\nres(a) = int[y: 0..1] (a*y - 4.0*y)^2\n"
     "e = @[b: R] res(f(b)) where f(t) = t*y", True),
    # the program function's own where
    ("f(t) = t*k where k = 2.0\nk = 9.0\nres(a) = int[y: 0..1] (a*f(y) - 4.0*y)^2\n"
     "e = @[b: R] res(b) where f(t) = 7.0", True),
    # a parameter of the helper's function that shares the helper's own name
    ("res(a) = int[y: 0..1] (f(y) - a*y)^2 where f(a) = 2.0*a\ne = @[b: R] res(b)", True),
    # the caller's function is the whole body: its k is the caller's
    ("k = 100.0\ng(a) = a\n"
     "e = @[b: R] g(b) where g(a) = int[y: 0..1] (a*k - 4.0)^2, k = 2.0", True),
    # a helper inside a helper, each with a function of one name
    ("f(t) = 1.0\nr2(a) = int[y: 0..1] (a*f(y) - 4.0)^2 where f(t) = 2.0\nres(a) = r2(a)\n"
     "e = @[b: R] res(b) where f(t) = 3.0", True)])
def test_every_name_means_what_it_means_where_it_was_written(src, satisfied):
    """F84, fifth round. The objective is the judge: the solver evaluates the
    real scopes, so the residual's mean square must be the objective."""
    w = sel.Program(src + START).run("e")
    (rms, _, ok, _), = w.residuals
    assert rms ** 2 == pytest.approx(float(w.objective), abs=1e-9)
    assert ok is satisfied, w.residuals
