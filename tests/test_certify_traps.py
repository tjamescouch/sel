"""Points that passed the gradient test and were certified, and are not minima."""
import numpy as np
import pytest

from sel import Program


@pytest.mark.parametrize("via", ["newton", "lbfgs"])
def test_small_units_do_not_certify_the_start(via):
    # 1 uA decay written in amps: the gradient is under 1e-6 everywhere
    t = np.linspace(0, 5, 40)
    w = Program(f"f = @[k: R] +[i] (q[i] - 1e-6 exp(-k t[i]))^2\nf via {via}",
                data={"t": t, "q": 1e-6 * np.exp(-0.7 * t)}).run("f")
    assert not w.certified or abs(float(w["k"]) - 0.7) < 1e-3, w


@pytest.mark.parametrize("src, best", [
    ("f = @[x: R] -x^2 st x >= 0, x <= 1", -1.0),
    ("f = @+[x: [2]] x[0]*x[1] st x[0]+x[1] <= 2, x >= 0", 1.0),
])
def test_a_tight_bound_without_a_multiplier_is_not_a_wall(src, best):
    w = Program(src).run("f")
    assert not w.certified or abs(float(w.objective) - best) < 1e-5, w


def test_nonnegative_factorization_leaves_zero():
    a = np.abs(np.random.default_rng(0).normal(size=(8, 2)))
    w = Program("f = @[U: [8, 2] >= 0] +[i] +[j] (M[i,j] - U[i].U[j])^2",
                data={"M": a @ a.T}).run("f")
    assert not w.certified or float(w.objective) < 1e-6, w
