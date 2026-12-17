"""Regressions from bug report 3 (SEL-16..24): one new regression and eight
variants of the first two reports' bugs that those fixes did not reach.

The theme of the report's testing suggestion: each fix is held to a variant
that differs in one respect -- called through a helper, called twice, with a
zero coefficient, from a poor starting point, or compiled -- and interpreted
and compiled programs must agree on the verdict as well as the value.
"""

import types

import numpy as np
import pytest

from sel import Program, SelError
from sel.compiler import compile_source


def compiled(src, data=None):
    m = types.ModuleType("m")
    exec(compile(compile_source(src, data or {}), "generated", "exec"), m.__dict__)
    return m.program(**(data or {}))


# ---------------------------------------------------------------- SEL-16

CONSTRAINED = r"""
f = @[x: [2]] (x[0] - 1)^4 + (x[1] - 2)^4 + (x[0] - x[1])^2 st x[0] + x[1] = 1
"""


@pytest.mark.parametrize("via", ["newton", "lbfgs"])
@pytest.mark.parametrize("start", [[0.0, 0.0], [1e4, -1e4]])
def test_constrained_solves_reach_the_optimum_from_any_start(via, start):
    # the AL subproblem is solved per-unit; from a far start the scale judged
    # at x0 is far too small once the iterate has moved, so the verdict must
    # follow the problem's own units, never the scaled subproblem's (SEL-16)
    w = Program(CONSTRAINED).run("f", via=via, start={"x": np.array(start)})
    assert w.converged
    assert w.violation < 1e-6
    np.testing.assert_allclose(w.objective, 2.75048, atol=1e-3)
    a, b = np.asarray(w["x"])
    # stationarity along the constraint, in original units
    g = abs(4 * (a - 1) ** 3 + 2 * (a - b) - 4 * (b - 2) ** 3 + 2 * (a - b)) / 2 ** 0.5
    assert g < 1e-4


def test_well_scaled_constrained_verdicts_are_unchanged():
    # the scale never engages on a well-scaled program (threshold 32), so its
    # arithmetic -- and any marginal float32 verdict -- is untouched
    w = Program(CONSTRAINED).run("f")
    assert w.converged and w.violation < 1e-8


# ---------------------------------------------------------------- SEL-17

def test_draws_in_a_helper_called_twice_are_independent():
    z = {"z": np.zeros(10)}
    src = r"""
P       = %[a] z[a]
roll(k) = draw(P, 1000)
a       = roll(0)
b       = roll(1)
same    = (+[i] (a[i] = b[i])) / 1000
"""
    same_i = float(Program(src, z).eval("same"))
    same_c = float(compiled(src, z).same())
    assert 0.03 < same_i < 0.25          # ~0.1 for independent uniform draws
    assert 0.03 < same_c < 0.25
    # and the two implementations draw the same streams
    assert same_i == same_c


def test_draws_in_an_indexed_definition_differ_by_row():
    data = {"z": np.zeros(10), "w": np.zeros(3)}
    src = r"""
P    = %[a] z[a]
S[r] = draw(P, 1000) + 0 * w[r]
same = (+[i] (S[0, i] = S[1, i])) / 1000
"""
    assert 0.03 < float(Program(src, data).eval("same")) < 0.25
    assert 0.03 < float(compiled(src, data).same()) < 0.25


def test_draw_streams_agree_between_interpreter_and_compiler():
    z = {"z": np.zeros(10)}
    src = "P = %[a] z[a]\nroll(k) = draw(P, 8)\na = roll(0)\n"
    ai = np.asarray(Program(src, z)["a"])
    ac = np.asarray(compiled(src, z).a())
    assert np.array_equal(ai, ac)


# ---------------------------------------------------------------- SEL-18

def test_splitting_a_windowed_split_again_stays_contiguous():
    src = r"""
D    = windows(C, 12)
Dall = train(D, 0.9)
Dtr  = train(Dall, 0.9)
Dval = test(Dall, 0.9)
"""
    data = {"C": np.arange(20000, dtype=np.int32)}

    def leak(tr, va):
        seen = set(np.asarray(tr).ravel().tolist())
        return float(np.mean([t in seen for t in np.asarray(va).ravel()]))

    p = Program(src, data)
    tr, va = p["Dtr"], p["Dval"]
    assert leak(tr.take(np.arange(tr.n))[1], va.take(np.arange(va.n))[1]) == 0.0

    pr = compiled(src, data)
    tr2, va2 = pr.Dtr(), pr.Dval()
    assert leak(tr2.take(np.arange(tr2.n))[1], va2.take(np.arange(va2.n))[1]) == 0.0
    assert (tr.n, va.n) == (tr2.n, va2.n)


def test_single_windowed_split_sizes_are_unchanged():
    # the parts are window sets now, but they hold exactly the old windows
    data = {"C": np.arange(20000, dtype=np.int32)}
    p = Program("D = windows(C, 12)\nDtr = train(D, 0.9)\nDte = test(D, 0.9)", data)
    assert (p["Dtr"].n, p["Dte"].n) == (17977, 1999)


# ---------------------------------------------------------------- SEL-19

def test_nested_equality_constrained_selection_descends():
    src = r"""
R(a) = @[z: [2]] (z[0]^2 - 1)^2 + 0.5 a z[0] + z[1]^2 st z[1] = 0.5
out  = @[a: R] (R(a)[0] + 1)^2 + (a - 1)^2
"""
    w = Program(src).run("out")
    assert w.converged
    np.testing.assert_allclose(float(w["a"]), 0.9970, atol=1e-3)
    np.testing.assert_allclose(w.objective, 0.0033, atol=1e-3)

    params, info = compiled(src).out_solve()
    # interpreted and compiled agree on the verdict as well as the value
    assert info["converged"]
    np.testing.assert_allclose(float(params["a"]), float(w["a"]), atol=1e-6)
    np.testing.assert_allclose(info["objective"], w.objective, atol=1e-6)


# ---------------------------------------------------------------- SEL-20

GRID = r"""
J(c) = int[x: 0..1, y: 0..1] (x y + c ||x - 1/2|| y)
base = J(0.0)
full = J(1.0)
fit  = @[c: R] (J(c) - 0.5)^2
"""


def test_grid_verdict_survives_a_zero_coefficient():
    # c = 0 hides the entangled norm; the separability verdict is judged at
    # generic values, so evaluating J(0) first must not approve J(1) (SEL-20)
    alone = float(Program(GRID).eval("full"))
    p = Program(GRID)
    p.eval("base")
    after = float(p.eval("full"))
    np.testing.assert_allclose(alone, 0.375, atol=1e-3)
    np.testing.assert_allclose(after, alone, atol=1e-12)


def test_grid_verdict_order_does_not_change_a_solve():
    w1 = Program(GRID).run("fit")
    p = Program(GRID)
    p.eval("base")
    w2 = p.run("fit")
    assert w1.converged and w2.converged
    np.testing.assert_allclose(float(w1["c"]), 2.0, atol=1e-2)
    np.testing.assert_allclose(float(w2["c"]), float(w1["c"]), atol=1e-9)


# ---------------------------------------------------------------- SEL-21

def test_a_dependent_selection_uses_the_stored_witness():
    src = r"""
fit = @ (?w - c)^2
h   = 1 + fit
g   = @[q: R] (q - fit)^2
"""
    p = Program(src, {"c": 3.0})
    w = p.run("fit", via="sgd(0.1, 1)")          # one step, deliberately short of 3
    fit = float(w["w"])
    assert abs(fit - 3.0) > 0.5                  # the point: not yet at the optimum
    np.testing.assert_allclose(float(p.eval("h")), 1 + fit, atol=1e-12)
    np.testing.assert_allclose(float(p.run("g")["q"]), fit, atol=1e-6)


def test_a_fresh_dependent_selection_still_solves_the_inner():
    src = "fit = @ (?w - c)^2\ng = @[q: R] (q - fit)^2\n"
    w = Program(src, {"c": 3.0}).run("g")
    np.testing.assert_allclose(float(w["q"]), 3.0, atol=1e-5)


# ---------------------------------------------------------------- SEL-22

@pytest.mark.parametrize("src", ["a = v[1 + 6]", "a = v[2..9]", "u = 2 v\na = u[7]"])
def test_compiled_indexing_is_bounds_checked(src):
    d = {"v": np.arange(5.0)}
    with pytest.raises(SelError):
        Program(src, d).eval("a")
    with pytest.raises(Exception):
        compiled(src, d).a()


def test_compiled_indexing_in_range_matches_the_interpreter():
    d = {"v": np.arange(5.0)}
    for src in ("a = v[2]", "a = v[1..3]", "u = 2 v\na = u[4]"):
        i = np.asarray(Program(src, d).eval("a"))
        c = np.asarray(compiled(src, d).a())
        np.testing.assert_allclose(i, c)


# ---------------------------------------------------------------- SEL-23

def test_integral_bounds_passed_as_helper_arguments_are_read():
    tail = " st u(0) = 1, u'(0) = 0\nosc via lsq disc u: cheb(32)"
    src = "J(u, T) = int[t: 0..T] (u''(t) + u(t))^2\nosc = @[u: R -> R] J(u, 10)" + tail
    w = Program(src).run("osc")
    assert (w["u"].fn.a, w["u"].fn.b) == (0.0, 10.0)
    assert w.converged


def test_kinks_are_found_at_any_helper_depth():
    for depth in (4, 6):
        defs = ["h1(z) = abs(z)"] + [f"h{k}(z) = h{k-1}(z)" for k in range(2, depth + 1)]
        w = Program("\n".join(defs) + f"\nf = @[x: R] h{depth}(x) + x^2").run("f")
        assert "not smooth" in w.note


def test_unreadable_integral_range_is_an_error_not_a_guess():
    # an integral exists but its bound cannot be evaluated: refusing beats
    # silently fitting the unknown on [-1, 1] (SEL-23); a selection with no
    # integral at all still gets the native interval (sampled-point policies)
    src = "J(u, T) = int[t: 0..T] u(t)^2\nosc = @[u: R -> R] J(u, q)\nosc via lsq disc u: cheb(8)"
    with pytest.raises(SelError, match="integration range"):
        Program(src).run("osc")


# ---------------------------------------------------------------- SEL-24

@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.int32])
def test_integer_data_does_not_overflow_when_squared(dtype):
    big = {np.uint8: 200, np.uint16: 60000, np.int16: 30000, np.int32: 60000}[dtype]
    d = {"X": np.array([big], dtype)}
    assert int(np.asarray(Program("a = X^2", d).eval("a"))[0]) == big * big
    assert int(np.asarray(compiled("a = X^2", d).a())[0]) == big * big


def test_juxtaposed_index_arithmetic_matches_starred():
    # SEL-29 (choreography report, 2026-12-17): `j s` juxtaposed inside an
    # index leaked a range-discovery Probe into a JAX op; the starred
    # spelling worked. Equivalent programs must agree.
    src = """
s = 2
x[i: 0..3] = i + 1
f(j)[t: 0..3] = x[mod(t + j {M} s, 4)]
g = +[j: 1..2] sum(f(j))
"""
    import sel
    vals = []
    for mul in ("", "* "):
        p = sel.Program(src.replace("{M} ", mul))
        vals.append(float(p.ev.value(p.eval("g"))))
    assert vals[0] == vals[1] == 20.0
