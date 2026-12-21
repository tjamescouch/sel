"""When Newton runs out of steps on unevenly scaled unknowns, the witness says
so. The convection report's rolls stalled at 100 steps on raw Chebyshev
coefficients, whose curvatures span many decades, with nothing to say why."""
import pytest

pytest.importorskip("jax")
import sel                                             # noqa: E402

SRC = """
c[i: 0..3] = {s}^i
fit = @[x: [4]] (+[i] (cosh(c[i] x[i] - 1) + (c[i] x[i])^4 / 10)) + (x[0] x[1] c[1])^2
fit via newton({steps})
"""
SAYS = "the unknowns are unevenly scaled"


def test_out_of_steps_on_uneven_unknowns_says_so():
    w = sel.Program(SRC.format(s="1e3", steps=3)).run("fit")
    assert not w.converged and w.iterations == 3
    assert SAYS in w.note and "span a factor of" in w.note


def test_out_of_steps_on_even_unknowns_does_not():
    w = sel.Program(SRC.format(s="1.0", steps=3)).run("fit")
    assert not w.converged
    assert SAYS not in w.note


def test_a_solve_that_converges_does_not():
    w = sel.Program(SRC.format(s="1e3", steps=200)).run("fit")
    assert w.converged
    assert SAYS not in w.note
