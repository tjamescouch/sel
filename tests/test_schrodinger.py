"""Chaining on a published solution inside `st` (the sellab-plan finding,
2026-12-16): a constraint may read an earlier solve's unknown, exactly as
an objective may. SEL-28 made publications a value fallback invisible to
env.has; free_names treated the invisible name as a for-all variable and
handed it collocation points, so `st int u1(x) u0(x) = 0` failed with
"u0 is not a function" while the same chain in an objective worked. The
schrodinger example is the production user of this shape and had no test
of its own."""
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "schrodinger"


def test_published_solution_usable_inside_st():
    # minimal form of the regression: h1 must see h0's solution as a value
    p = sel.Program("""
h0 = @[u0: R -> R] int[x: 0..1] (u0(x) - x)^2
h1 = @[u1: R -> R] int[x: 0..1] (u1(x) - 1)^2 st int[x: 0..1] u1(x) u0(x) = 0
""")
    w0 = p.run("h0")
    w1 = p.run("h1")
    assert w0.converged and w1.converged
    assert float(w1.violation) < 1e-6
    # the orthogonality holds on an independent grid, not just in the solver
    xs = np.linspace(0.0, 1.0, 2001)
    u0 = np.array([float(w0["u0"](x)) for x in xs])
    u1 = np.array([float(w1["u1"](x)) for x in xs])
    assert abs(np.trapezoid(u1 * u0, xs)) < 1e-5


def test_implicit_reduction_index_still_not_published():
    # the SEL-28 protection must not erode: k is published by the solve
    # (k = 1), yet inside a definition it stays an implicit reduction
    # index -- the sum over k, never the published scalar
    src = """
kfit = @+[k: R] -(k - 1)^2
kfit via lbfgs
c[i: 0..2] = u[i, k] v[k]
"""
    u = np.arange(9.0).reshape(3, 3)
    v = np.array([1.0, 1.0, 1.0])
    p = sel.Program(src, data={"u": u, "v": v})
    w = p.run("kfit")
    assert w.converged and abs(float(p.eval("kfit")) - 1.0) < 1e-6
    np.testing.assert_allclose(np.asarray(p.eval("c")), u @ v, atol=1e-8)


def test_schrodinger_ground_and_first_excited():
    # the example itself: harmonic oscillator levels via deflation -- the
    # first excited state's selection chains on the published ground state.
    # Starts as in run.py: the zero function is a symmetric saddle (zero
    # gradient, constraints unmoved), so each solve gets a crude sketch.
    from numpy.polynomial import chebyshev as Ch
    L = 6.0
    g = lambda x: np.exp(-x ** 2 / 2)  # noqa: E731
    start = lambda f: Ch.chebinterpolate(lambda s: f(L * s), 47)  # noqa: E731
    src = (here / "schrodinger.sel").read_text()
    p = sel.Program(src)
    w0 = p.run("h0", start={"u0": start(g)})
    w1 = p.run("h1", start={"u1": start(lambda x: x * g(x))})
    assert w0.converged and w1.converged
    assert abs(float(w0.objective) - 0.5) < 1e-8
    assert abs(float(w1.objective) - 1.5) < 1e-8


def test_published_scalar_stays_a_for_all_variable():
    # F12 regression: an earlier solve publishing a scalar x must not
    # turn a later for-all constraint over x into a single-point one --
    # both run orders agree, and the inequality holds across the domain
    src = """
f = @[x: R] (x - 0.5)^2
g = @[u: R -> R] int[t: 0..1] u(t)^2 st u(x) >= 1 + x
g via newton disc u: cheb(12)
"""
    for run_f_first in (False, True):
        p = sel.Program(src)
        if run_f_first:
            wf = p.run("f")
            assert abs(float(wf.objective)) < 1e-10
        w = p.run("g")
        assert w.converged
        for x in (0.0, 0.25, 0.5, 0.75, 1.0):
            u = float(w["u"](x))
            assert u >= 1 + x - 1e-6, (run_f_first, x, u)
