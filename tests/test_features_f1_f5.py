"""The bug-report feature requests: sweep (F1), refine (F2), witness verdict
fields (F3), edit (F4), and the softmax binder (F5)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

import sel  # noqa: E402
from sel import Program  # noqa: E402
from sel.parser import parse_expr  # noqa: E402
from sel.printer import to_ascii  # noqa: E402


# --------------------------------------------------------------- F1: sweep

def test_sweep_matches_fresh_program_runs():
    src = "fit = @[x: [1]] ||x - 1||^2\nfit via sgd(lr, 5)"
    p = Program(src, data={"lr": 0.05})
    s = p.sweep("fit", lr=[0.05, 0.4], seed=range(2))
    assert s.objective.shape == (2, 2)
    for i, lr in enumerate([0.05, 0.4]):
        for j in range(2):
            ref = Program(src, data={"lr": lr}, seed=j).run("fit")
            assert s.objective[i, j] == ref.objective
            np.testing.assert_array_equal(s["x"][i, j], np.asarray(ref["x"]))
    assert s.witnesses[1, 0].objective == s.objective[1, 0]
    assert "lr(2) x seed(2)" in repr(s)


def test_sweep_replaces_a_defined_constant():
    # blow-up ladder report (17 Dec 2026): sweeping a symbol the program
    # DEFINES used to pass it as data, which the definition shadows -- every
    # entry silently solved the same program. A defined constant is now
    # replaced per value, as edit() would.
    src = "a = 1.0\nfit = @[x: R] (x - a)^2\nfit via newton"
    s = Program(src).sweep("fit", a=[1.0, 2.0, 3.0])
    got = [float(np.asarray(w)) for w in s["x"]]
    np.testing.assert_allclose(got, [1.0, 2.0, 3.0], atol=1e-8)


def test_sweep_refuses_a_function_definition_axis():
    src = "f(x) = x^2\nfit = @[x: R] (x - f(2.0))^2\nfit via newton"
    with pytest.raises(sel.SelError, match="plain constants only"):
        Program(src).sweep("fit", f=[1.0, 2.0])


def test_sweep_needs_an_axis():
    p = Program("fit = @[x: R] (x - 1)^2")
    with pytest.raises(sel.SelError):
        p.sweep("fit")


# -------------------------------------------------------------- F2: refine

WIGGLE = ("fit = @[u: R -> R] int[x: 0..1] (u(x) - g(x))^2 where g(x) = sin(12 x)\n"
          "fit via newton disc u: cheb(6) quad 10")


def test_refine_flags_an_under_resolved_ladder():
    r = Program(WIGGLE).refine("fit", u=[4, 6, 8], quad=[8, 10, 12])
    assert not r.resolved
    assert "NOT resolved" in repr(r)


def test_refine_passes_a_resolved_ladder():
    r = Program(WIGGLE).refine("fit", u=[6, 16, 28], quad=[10, 22, 36])
    assert r.resolved
    assert r.objectives[-1] < 1e-12
    assert r.moves[-1] < 1e-12
    assert r.solution_moves[-1] is not None and r.solution_moves[-1] < 1e-3


def test_refine_over_a_data_symbol():
    p = Program("fit = @[w: [n]] +[i] (w[i] - i)^2\nfit via lbfgs", data={"n": 3})
    r = p.refine("fit", n=[3, 6])
    assert r.resolved                      # exact at every size: nothing moves
    assert len(r.witnesses) == 2
    assert np.asarray(r.witnesses[1]["w"]).shape == (6,)


def test_refine_rejects_unknown_names_and_short_ladders():
    p = Program(WIGGLE)
    with pytest.raises(sel.SelError):
        p.refine("fit", nope=[1, 2])
    with pytest.raises(sel.SelError):
        p.refine("fit", u=[8])


# ------------------------------------------- F3: reason / curvature fields

def test_witness_reason_and_curvature_fields():
    w = Program("f = @[x: [2]] ||x - 1||^2\nf via newton").run("f")
    assert w.reason == "gradient"
    assert w.curvature == "strict"

    w = Program("f = @[x: [2]] (||x||^2 - 1)^2\nf via lbfgs start x: x0",
                data={"x0": np.array([1.0, 0.3])}).run("f")
    assert w.reason == "gradient"
    assert w.curvature == "flat"           # a curved valley of minimisers

    w = Program("f = @[p: [2]] p[0]^2 - p[1]^2 + p[1]^4 / 4").run("f")
    assert w.curvature == "saddle"
    assert w.converged is False and w.reason == "gradient"


def test_witness_reason_budget_for_stochastic():
    src = ("D = data(X)\nfit = @[m: [2]] E[x ~ D] ||x - m||^2\n"
           "fit via adam(0.05, 60) batch 8")
    w = Program(src, data={"X": np.random.default_rng(0).normal(size=(64, 2))}).run("fit")
    assert w.reason == "budget"
    assert w.curvature is None


# ---------------------------------------------------------------- F4: edit

GRPOISH = """pi(W, c) = %[a] -W[c, a]
f = @[w: [4]] +[g] (w[g] - A(w)[g])^2 where A(w)[g] = w[g] * 2
th[k] = th[k - 1] + 1
th[0] = 0
"""


def test_edit_replaces_a_where_definition():
    p = Program(GRPOISH)
    p2 = p.edit(A="A(w)[g] = w[g] * 3")
    assert "w[g] * 3" in p2.source and "w[g] * 2" not in p2.source
    w = p2.run("f")
    assert w.converged and w.objective < 1e-12


def test_edit_errors_name_the_problem():
    p = Program(GRPOISH)
    with pytest.raises(sel.SelError, match="no definition named"):
        p.edit(B="B = 1")
    with pytest.raises(sel.SelError, match="defines 'C'"):
        p.edit(A="C = 1")
    with pytest.raises(sel.SelError, match="ambiguous"):
        p.edit(th="th = 1")


def test_edit_picks_a_recurrence_equation_by_index():
    p = Program(GRPOISH)
    p2 = p.edit(th="th[k] = th[k - 1] + 2")
    lines = p2.source.splitlines()
    assert any(l.strip() == "th[k] = th[k - 1] + 2" for l in lines)
    assert any(l.strip() == "th[0] = 0" for l in lines)
    p3 = p.edit(th="th[0] = 5")
    assert any(l.strip() == "th[0] = 5" for l in p3.source.splitlines())
    assert any("th[k - 1] + 1" in l for l in p3.source.splitlines())


def test_edit_keeps_data_and_gives_the_same_program_as_source_surgery():
    base = "g(c) = %[a] -(W[c, a] / t)\nscore = E[a ~ g(0)] a"
    p = Program(base, data={"W": np.array([[0.0, 1.0]]), "t": 2.0})
    p2 = p.edit(g="g(c) = %[a] -(W[c, a] / (2 t))")
    ref = Program("g(c) = %[a] -(W[c, a] / (2 t))\nscore = E[a ~ g(0)] a",
                  data={"W": np.array([[0.0, 1.0]]), "t": 2.0})
    np.testing.assert_allclose(np.asarray(p2.eval("score")), np.asarray(ref.eval("score")),
                               rtol=1e-15)


# ------------------------------------------------------- F5: softmax binder

def test_softmax_binder_is_softmin_of_the_negative():
    W = np.array([[1.0, 2.0, 0.5], [0.0, 3.0, 1.0]])
    p = Program("pi(c) = softmax[a] W[c, a]\nq(c) = softmax[a; 2] W[c, a]", data={"W": W})
    for c in range(2):
        got = [float(np.asarray(p.eval(f"pi({c}) {a}"))) for a in range(3)]
        np.testing.assert_allclose(got, np.exp(W[c]) / np.exp(W[c]).sum(), rtol=1e-12)
        got = [float(np.asarray(p.eval(f"q({c}) {a}"))) for a in range(3)]
        np.testing.assert_allclose(got, np.exp(W[c] / 2) / np.exp(W[c] / 2).sum(), rtol=1e-12)


def test_softmax_prints_as_the_softmin_form_and_round_trips():
    e = parse_expr("softmax[a; 2] W[c, a]")
    printed = to_ascii(e)
    assert printed == "%[a; 2] -W[c, a]"
    assert repr(parse_expr(printed)) == repr(e)


def test_softmax_without_the_bracket_is_an_ordinary_name():
    p = Program("softmax(x) = x + 1\ny = softmax(2)")
    assert float(np.asarray(p.eval("y"))) == 3.0


def test_refine_does_not_call_a_failed_ladder_resolved():
    # from a zero start this ground-state program collapses to u = 0 with its
    # normalisation constraint violated at every level: the objective is
    # perfectly stable, and that must not count as resolved
    src = ("e = @[u: R -> R] int[x: 0..1] (('[x] u(x))^2 + V(x) u(x)^2)\n"
           "  st int[x: 0..1] u(x)^2 = 1\n"
           "V(x) = 40 (x - 0.5)^2\n"
           "e via lbfgs disc u: cheb(8) quad 12")
    r = Program(src).refine("e", u=[8, 16], quad=[12, 22])
    assert r.witnesses[-1].violation > 1e-6
    assert not r.resolved
    assert "did not cleanly solve" in repr(r)
