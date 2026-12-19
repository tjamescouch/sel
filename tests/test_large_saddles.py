"""A saddle is not an optimum at any size: these all used to be certified, or
left at a stationary point that is no minimum."""
import numpy as np
import pytest

import sel
from sel._prelude import escape_direction
from sel.compiler import compile_source


def _well(n, extra=""):
    """One coordinate is a maximum at the zero start; the minimum is -1/4."""
    c = np.ones(n)
    c[0] = -1.0
    return f"b = @[x: [{n}]] +[i] (c[i] x[i]^2 + x[i]^4){extra}\nb via lbfgs\n", dict(c=c)


@pytest.mark.parametrize("n", [500, 2500])
def test_unconstrained(n):
    src, data = _well(n)
    w = sel.Program(src, data=data).run("b")
    assert w.converged is False and w.curvature == "saddle" and "saddle point" in w.note


def test_unconstrained_compiled():
    src, data = _well(500)
    scope = {"__name__": "compiled"}
    exec(compile_source(src, data=data), scope)
    _, info = scope["program"](**data).b_solve()
    assert info["converged"] is False


@pytest.mark.parametrize("n", [300, 2500])
def test_bounds(n):
    src, data = _well(n, "\n  st x >= -5, x <= 5")
    w = sel.Program(src, data=data).run("b")
    assert w.converged and float(w.objective) == pytest.approx(-0.25, abs=1e-8)


@pytest.mark.parametrize("n", [300, 2500])
def test_on_a_sphere_from_the_wrong_eigenvector(n):
    start = np.zeros(n)
    start[n // 2] = 1.0
    w = sel.Program(f"w = @[x: [{n}]] +[i] d[i] x[i]^2\n  st x . x = 1\n"
                    "w via lbfgs start x: s\n",
                    data=dict(d=np.linspace(1, 3, n), s=start)).run("w")
    assert w.converged and float(w.objective) == pytest.approx(1.0, abs=1e-6)
    assert w.certified is (n == 300)            # a search proves nothing


def test_the_search_is_one_sided():
    d = np.linspace(0.0, 5.0, 3000)
    assert escape_direction(lambda x: x @ (d * x), np.zeros(3000)) is None    # flat is no saddle
    d[7] = -0.01
    v = escape_direction(lambda x: x @ (d * x), np.zeros(3000))
    assert v is not None and v @ (d * v) < 0
    blocked = np.ones(3000)
    blocked[7] = 0.0
    assert escape_direction(lambda x: x @ (d * x), np.zeros(3000), lambda u: u * blocked) is None


def test_a_check_that_crashes_is_not_a_check_that_passed(monkeypatch):
    import importlib
    methods = importlib.import_module("sel.solvers.methods")

    def broken(*a):
        raise RuntimeError("no")
    src = "e = @[x:[3]] ||x||^2 st x[0] + x[1] = 1\ne via lbfgs\n"
    assert sel.Program(src).run("e").certified
    monkeypatch.setattr(methods.jax, "hessian", broken)
    w = sel.Program(src).run("e")
    assert not w.certified and "did not run" in w.note
