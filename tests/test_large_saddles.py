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


def _compiled(src, data, name="b"):
    scope = {"__name__": "compiled"}
    exec(compile_source(src, data=data), scope)
    return getattr(scope["program"](**data), name + "_solve")()


def test_unconstrained_compiled():
    _, info = _compiled(*_well(500))
    assert info["converged"] is False


def _hidden(n, extra=""):
    """A saddle whose way down is one direction in the crowd, a tiny part of
    the spectrum: the search misses it."""
    c = np.geomspace(1e-2, 1000, n)
    c[n // 2] = -0.2
    return f"b = @[x: [{n}]] +[i] (c[i] x[i]^2 + x[i]^4){extra}\nb via lbfgs\n", dict(c=c)


@pytest.mark.parametrize("extra", ["", "\n  st x >= -5, x <= 5"])
@pytest.mark.parametrize("n", [500, 2500])
def test_a_search_that_found_nothing_certifies_nothing(n, extra):
    """F148: these were certified at 0, without a word."""
    src, data = _hidden(n, extra)
    _, info = _compiled(src, data)
    w = sel.Program(src, data=data).run("b")
    if n == 500:                                # the check is exact here
        if extra:                               # and bounds are re-solved off it
            assert w.certified and float(w.objective) == pytest.approx(-0.01, abs=1e-8)
            assert info["converged"] and info["objective"] == pytest.approx(-0.01, abs=1e-8)
        else:
            assert w.converged is False and w.curvature == "saddle"
            assert info["converged"] is False and "saddle" in info["note"]
    else:
        assert info["converged"] is None and "saddle check skipped" in info["caveats"]
        assert "too many unknowns" in info["note"] and "too many unknowns" in w.note
        assert not w.certified and "saddle check skipped" in w.caveats


@pytest.mark.parametrize("st,via", [
    ("x[1] <= 5.0", "lbfgs"), ("x[0] = 0.0", "newton"), ("x[0] = 0.0", "lbfgs"),
    ("x[0] + x[1] <= 5.0", "newton"), ("x[0] <= 0.0, x[0] + x[1] <= 5.0", "newton")])
def test_compiled_constrained_solves_look_at_the_free_directions(st, via):
    """F149: the compiled solve returned before its curvature check whenever
    there was a constraint, and reported this saddle as converged. It now
    goes on from there, as the interpreter does."""
    src = "b = @[x: [2]] x[0]^2 - x[1]^2 + x[1]^4 st %s\nb via %s%s\n"
    for start in ("", " start x: [0.0, 0.5]"):
        _, info = _compiled(src % (st, via, start), {})
        assert info["converged"] and info["note"] == ""
        assert info["objective"] == pytest.approx(-0.25, abs=1e-8)


def test_compiled_constraints_that_hold_the_saddle_still():
    """The negative direction is not free, or the constraint bends it up."""
    for src in ("b = @[x: [2]] x[0]^2 - x[1]^2 st x[1] = 0.0\nb via lbfgs\n",
                "b = @[x: [2]] x[0]^2 - x[1]^2 st x[1] >= 0.5, x[1] <= 0.5\nb via lbfgs\n",
                "b = @[x: [2]] x[0] st ||x||^2 = 1\nb via lbfgs start x: [-1.0, 0.1]\n"):
        _, info = _compiled(src, {})
        assert info["converged"] and info["note"] == "", info


def test_a_compiled_check_that_did_not_run_says_so():
    """And does not say converged: nothing has ruled the saddle out."""
    src = "b = @[x: [2]] x[1]^2 + 0 max(x[0], x[1]) st x[0] + x[1] <= 5\nb via lbfgs\n"
    _, info = _compiled(src, {})
    assert info["converged"] is None and "not smooth (max)" in info["note"]
    assert info["caveats"] == ["non-smooth objective under a gradient method"]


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


@pytest.mark.parametrize("extra", ["", " st x[0] <= 5"])
def test_an_unconstrained_or_bounded_check_that_crashes_says_so(monkeypatch, extra):
    import importlib

    def broken(*a, **k):
        raise RuntimeError("no")
    src = f"e = @[x:[3]] ||x||^2{extra}\ne via lbfgs\n"
    assert sel.Program(src).run("e").certified
    monkeypatch.setattr(importlib.import_module("sel.solvers.solve"), "second_order", broken)
    monkeypatch.setattr(importlib.import_module("sel.solvers.methods").jax, "hessian", broken)
    w = sel.Program(src).run("e")
    assert w.converged and not w.certified and "did not run" in w.note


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
