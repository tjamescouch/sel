"""Regression tests for review findings F158, F225, F281, F283, F284, F285, F292, F293.

Each fails on the tree before its fix."""
import numpy as np
import pytest

pytest.importorskip("jax")
import sel


def test_f292_indexed_power_overflows_to_real():
    src = (
        "w[i: 0..2] = 10 + i\n"
        "y[k: 0..2] = w[k]^20\n"
        "v = [10, 20, 30]\n"
        "yv[k: 0..2] = v[k]^20\n"
        "f(n) = n^40\n"
        "yf[k: 0..2] = f(k + 10)\n"
    )
    p = sel.Program(src)
    np.testing.assert_allclose(np.asarray(p.eval("y")), [1e20, 11.0**20, 12.0**20], rtol=1e-12)
    np.testing.assert_allclose(np.asarray(p.eval("yv")), [10.0**20, 20.0**20, 30.0**20], rtol=1e-12)
    np.testing.assert_allclose(np.asarray(p.eval("yf")), [10.0**40, 11.0**40, 12.0**40], rtol=1e-12)


def test_f284_boundary_axis_ignores_other_calls():
    src = (
        "r = @[u: (0..1, 0..4) -> R] int[x: 0..1] int[y: 0..4] (u(x, y) - x - y)^2 st atan2(y, 1) = u(0, y)\n"
        "r via lsq disc u: cheb(8, 8)\n"
    )
    w = sel.Program(src).run("r")
    assert w.converged
    assert abs(float(w["u"](0, 4)) - np.arctan2(4, 1)) < 1e-2


def test_f283_best_fit_far_start_and_product_of_squares():
    w1 = sel.Program("r = @[x: R] (x^2 - 2)^2 + (x - 3)^2\nr via newton start x: 10000.0").run("r")
    assert w1.squares[2] is False
    w2 = sel.Program("r = @[x: R, y: R] (x - 1)^2 * (y - 2)^2 + (x - 1)^2\nr via newton start x: 3.0, y: 0.0").run("r")
    assert w2.squares is None


def test_f281_nested_selection_escapes_saddle_compiled():
    src = (
        "b(t) = @[z: R] (z^2 - 1)^2 / 4 + 0.1 t z^3\n"
        "b via newton\n"
        "a = @[t: R] (b(t) - 1)^2 + (t - 1)^2\n"
        "a via newton start t: 1.0\n"
    )
    from sel.compiler import compile_source
    ns = {"__name__": "compiled"}
    exec(compile_source(src, strict=True), ns)
    params, info = ns["program"]().a_solve()
    assert info["converged"]
    assert abs(float(info["objective"]) - 1.0) > 0.1


def test_f225_nonlinear_equality_certified():
    w = sel.Program("f = max[x: [2]] (x[0]-2)^2 + (x[1]-1)^2 st x[0]^2 + x[1]^2 = 1").run("f")
    assert w.certified


def test_f293_minimisation_far_up_steep_wall():
    w = sel.Program("r = @[x: R] x^4\nr via lbfgs(2) start x: 10000000.0").run("r")
    assert "unbounded" not in w.note
    assert "steep wall" in w.note


def test_f285_via_root_zero_step():
    w1 = sel.Program("r = @[x: R] 0 st sqrt(x) = 0\nr via root start x: 0.0").run("r")
    assert w1.converged
    w2 = sel.Program("r = @[x: R] 0 st x = 1\nr via root(0) start x: 1.0").run("r")
    assert w2.converged


def test_f158_residuals_parameterized_diff():
    p = sel.Program(
        "fit = @[w: [2]] +[i] r(i)^2 where r(i) = y[i] - X[i] . w",
        data={"X": [[1, 0], [0, 1], [1, 1]], "y": [1, 2, 4]},
    )
    w = p.run("fit")
    res = w.problem.residuals()
    assert len(res) == 1
    assert len(res[0][1]) == 3
