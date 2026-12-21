"""Per-program precision: `dtype: f32`, and `certify: f64`, which solves in
float32 and then judges the returned point once in float64."""
import numpy as np
import pytest

pytest.importorskip("jax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import sel  # noqa: E402

F32 = {"dtype": "f32"}
BOTH = {"dtype": "f32", "certify": "f64"}


def ridge(scale=1.0):
    rng = np.random.default_rng(3)
    X = scale * rng.normal(size=(200, 8))
    return {"X": X, "y": X @ rng.normal(size=8) + 0.1 * rng.normal(size=200)}


FIT = "fit = @[w: [8]] ||y - X w||^2 / 200\n"


def test_one_program_in_f32_leaves_the_process_in_f64():
    before = sel.Program(FIT, data=ridge()).run("fit")
    p = sel.Program(FIT, data=ridge(), config=F32)
    w = p.run("fit")
    assert w.dtype == "float32" and w.converged and "[float32]" in repr(w)
    assert p.scope.vars["w"].dtype == jnp.float32
    assert p.eval("X w").dtype == np.float32
    assert jax.config.jax_enable_x64 and jnp.asarray(1.0).dtype == jnp.float64
    after = sel.Program(FIT, data=ridge()).run("fit")
    assert after.dtype == "float64" and after.objective == before.objective
    assert np.array_equal(after["w"], before["w"])


def test_certified_in_f64_reports_f64_numbers():
    d = ridge(0.25)
    w = sel.Program(FIT, data=d, config=BOTH).run("fit")
    assert w.certified and w.dtype == "solved in f32, certified in f64"
    assert "[solved in f32, certified in f64]" in repr(w)
    x = np.asarray(w["w"])
    assert np.array_equal(x, x.astype(np.float32))     # the f32 point, unmoved
    r = d["y"] - d["X"] @ x
    assert float(w.objective) == pytest.approx(r @ r / 200, rel=1e-14)
    g = 2 * d["X"].T @ (d["X"] @ x - d["y"]) / 200
    assert w.grad_norm == pytest.approx(np.linalg.norm(g), rel=1e-6)
    best = sel.Program(FIT, data=d).run("fit")
    assert 0 <= w.objective - best.objective < 1e-10


def test_an_ordinary_fit_is_finished_from_the_f32_answer():
    """Float32 stops a little short of the float64 bar on the same fit with
    unit-size data: measured, not certified. A float64 solve started there
    has almost nothing left to do."""
    w = sel.Program(FIT, data=ridge(), config=BOTH).run("fit", via="lbfgs")
    assert w.converged is False and 1e-6 < w.grad_norm < 1e-4
    q = sel.Program(FIT, data=ridge())
    cold = q.run("fit", via="lbfgs")
    done = q.run("fit", via="lbfgs", start={"w": w["w"]})
    assert done.certified and done.iterations < cold.iterations


def test_f32_noise_is_not_certified():
    """Float32 accepts this; its float64 gradient is far over the bar."""
    src = "fit = @[x: [2]] (1000.0 * (x[0] - 0.1))^2 + (x[1] - 0.3)^2\nfit via newton\n"
    assert sel.Program(src, config=F32).run("fit").converged
    w = sel.Program(src, config=BOTH).run("fit")
    assert w.converged is False and not w.certified
    assert w.dtype == "solved in f32, measured in f64"
    assert w.grad_norm > 1e-4 and "float64 gradient" in w.note


CONSTRAINED = ("fit = @[x: [3]] ||x - 1||^2 st x[0] + x[1] + x[2] = 1.5, x[0] <= 0.25\n"
               "fit via lbfgs\n")


def test_constraints_are_judged_with_multipliers_of_their_own():
    w = sel.Program(CONSTRAINED, config=BOTH).run("fit")
    assert np.allclose(w["x"], [0.25, 0.625, 0.625], atol=1e-4)
    assert w.converged == (w.grad_norm <= 1e-6 * (1 + w.objective)
                           and w.violation <= 1e-6)


def test_measuring_accepts_the_optimum_and_nothing_else():
    """measure_at on points chosen by hand: the exact optimum passes; a
    feasible non-optimum, an infeasible point and a saddle do not."""
    from sel.solvers.methods import measure_at

    def F(z):
        return jnp.sum((z - 1.0) ** 2)

    def RES(z):
        return jnp.atleast_1d(jnp.sum(z) - 1.5), jnp.atleast_1d(z[0] - 0.25)

    def verdict(f, res, x):
        return measure_at(f, res, res, np.asarray(x, float))[1]
    assert verdict(F, RES, [0.25, 0.625, 0.625])["converged"]
    assert not verdict(F, RES, [0.0, 0.75, 0.75])["converged"]
    assert not verdict(F, RES, [0.25, 0.6, 0.65])["converged"]
    assert not verdict(F, RES, [0.25, 0.625, 0.626])["converged"]
    # a tight bound whose multiplier would have to be negative: F falls inward
    assert not verdict(lambda z: jnp.sum((z + 1.0) ** 2),
                       lambda z: (jnp.zeros(0), z), [0.0, 0.0])["converged"]
    # stationary along the constraint, but a maximum there
    s = verdict(lambda z: z[0] ** 2 - z[1] ** 2,
                lambda z: (jnp.atleast_1d(z[0]), jnp.zeros(0)), [0.0, 0.0])
    assert not s["converged"] and "saddle" in s["stop"]


def test_a_saddle_is_not_certified():
    src = "e = @[x: [2]] x[0]^2 - x[1]^2 + x[1]^4\ne via newton\n"
    assert not sel.Program(src, config=BOTH).run("e").certified


def test_functions_chains_and_budgets():
    src = ("e = @[u: R -> R] int[t: 0..1] (('[t] u(t))^2 / 2 - u(t)) st u(0.0) = 0, u(1.0) = 0\n"
           "e via newton disc u: cheb(6)\n"
           "two = @[a: R] (a - u(0.5))^2\n"
           "fit = @[w: [8]] ||y - X w||^2 / 200\nfit via adam(0.05, 300)\n")
    p = sel.Program(src, data=ridge(), config=BOTH)
    w = p.run("e")
    assert "in f64" in w.dtype and float(w.objective) == pytest.approx(-1 / 24, abs=1e-5)
    assert float(p.eval("u(0.5)")) == pytest.approx(0.125, abs=1e-5)
    f = p.run("fit")
    assert f.converged is None and f.dtype == "solved in f32, measured in f64"


def test_settings_are_checked():
    from sel.compiler import compile_source
    from sel.values import SelError
    for cfg, msg in [({"dtype": "f16"}, "f32 or f64"),
                     ({"certify": "f64"}, "needs dtype: f32"),
                     ({"dtype": "f64", "certify": "f64"}, "needs dtype: f32")]:
        with pytest.raises(SelError, match=msg):
            sel.Program(FIT, data=ridge(), config=cfg)
    with pytest.raises(SelError, match="certify"):
        sel.Program("e = @[x: R] (x - 1)^2\ne via nelder\n", config=BOTH).run("e")
    with pytest.raises(SelError, match="min-max"):
        sel.Program("e = @[x: R] ^[y: R] x^2 + x y - y^2\n", config=BOTH).run("e")
    with pytest.raises(Exception, match="SEL_F32=1"):
        compile_source("e = @[x: R] (x - 1)^2\n", config=F32)


def test_a_solved_function_is_called_in_the_precision_it_was_solved_in():
    """F150: w["u"] and w.fn raised a dtype error after a float32 solve, the
    solve being over and the process back in float64."""
    src = ("e = @[u: R -> R] int[t: 0..1] (u(t) - t)^2 where h(x) = 2*u(x), k = u(0.25)\n"
           "e via newton disc u: cheb(4)\n")
    for config in (F32, BOTH, None):
        w = sel.Program(src, config=config).run("e")
        assert float(w["u"](0.5)) == pytest.approx(0.5, abs=1e-5)
        assert float(w["u"].derivative(0.5)) == pytest.approx(1.0, abs=1e-4)
        assert float(w.fn("h")(0.5)) == pytest.approx(1.0, abs=1e-5)
        assert float(w.fn("k")) == pytest.approx(0.25, abs=1e-5)
        grid = np.asarray(w.fn("h", grid=True)(np.array([0.1, 0.5])))
        assert np.allclose(grid, [0.2, 1.0], atol=1e-5)
        assert grid.dtype == (np.float32 if config is F32 else np.float64)
        assert jnp.asarray(1.0).dtype == jnp.float64


def test_an_f32_solve_does_not_certify_a_saddle():
    """The curvature check needs float64, so in float32 the witness says it
    did not run; a float64 second opinion settles it."""
    src = "e = @[x: [2]] x[0]^2 - x[1]^2 + x[1]^4\ne via newton\n"
    w = sel.Program(src, config=F32).run("e")
    assert not w.certified and "saddle check skipped" in w.caveats and "did not run" in w.note
    fine = sel.Program(FIT, data=ridge(0.25), config=BOTH).run("fit")
    assert fine.certified and fine.caveats == []


def test_one_float32_step_of_the_objective_is_not_a_lower_point():
    """A float32 objective moves in steps of about 1e-7 of its size. The probe
    for a lower point next to the answer must not take one such step for a way
    down: on some machines it did, and a good float32 solve was not certified."""
    from sel.solvers.probe import lower_point
    one = float(np.spacing(np.float32(0.02)))            # the step at this size
    def f(z):                                             # a bowl at 0, rounded,
        r2 = float(z @ z)                                 # one step low on one side
        return float(np.float32(0.02 + r2)) - (one if z[0] > 0 and r2 < 1e-8 else 0.0)
    x = np.zeros(8)
    eps32 = float(np.finfo(np.float32).eps)
    assert lower_point(f, None, x, eps=eps32) is None
    assert lower_point(f, None, x) is not None            # read as float64, it is a drop
    # a real way down is still found in float32
    slope = lambda z: float(np.float32(0.02 + z @ z - 0.1 * z[0]))
    assert lower_point(slope, None, x, eps=eps32) is not None
