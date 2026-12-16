"""The 1.0.0 core audit: meaning must not be rediscovered from names, modes or
example values (SEL-25..28).

SEL-25  a definition's value depended on who asked first: a solve's mode
        (samples, quad scale) could be cached into a global def permanently
SEL-26  the compiler baked example data into bounds and starts as literals
SEL-27  the compiled solver stack drifted from the interpreter's (a saddle
        passed as converged); curvature_verdict is now single-sourced
SEL-28  names were used as identity: a local def picked up a global strategy
        line, and published solutions changed what definitions mean
"""
import importlib.util
import warnings

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program  # noqa: E402
from sel.compiler import compile_source  # noqa: E402


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- SEL-25

SRC_25 = """
m   = E[z ~ N] z^2
fit = @[x: R] (x - m)^2
fit via newton samples 4
"""


def test_solve_modes_do_not_poison_definitions():
    # the solve's `samples 4` must not become m's permanent value
    p = Program(SRC_25, seed=0)
    p.run("fit")
    after = float(p.eval("m"))
    fresh = float(Program(SRC_25, seed=0).eval("m"))
    assert after == fresh


def test_objective_inherits_solve_modes():
    # during the solve, m IS the 4-sample average: via controls the whole solve
    p = Program(SRC_25, seed=0)
    x = float(p.run("fit")["x"])
    assert abs(x - float(p.eval("m"))) > 1e-6     # not the default-samples m
    q = Program(SRC_25.replace("samples 4", "samples 4000"), seed=0)
    assert abs(float(q.run("fit")["x"]) - 1.0) < 0.1


def test_requad_probe_sees_through_definitions():
    # an under-resolved integral must flag the witness whether it is written
    # inline or behind a definition: equivalent programs agree
    inline = Program(
        "fit = @[x: R] (x - int[t: 0..1] sqrt(t))^2\nfit via newton quad 3",
        seed=0).run("fit")
    behind = Program(
        "s = int[t: 0..1] sqrt(t)\nfit = @[x: R] (x - s)^2\nfit via newton quad 3",
        seed=0).run("fit")
    assert not inline.converged
    assert not behind.converged
    assert abs(float(inline["x"]) - float(behind["x"])) < 1e-12


# ---------------------------------------------------------------- SEL-26

SRC_26 = """
best = @+[x: [2]] +[i] x[i] st x <= cap
best via newton start x: [cap / 2, 0.0]
"""


def test_compiled_bounds_and_starts_track_data(tmp_path):
    code = compile_source(SRC_26, data={"cap": 1.0}, strict=True)
    f = tmp_path / "sel26.py"
    f.write_text(code)
    m = load_module(f, "sel26")
    for cap in (1.0, 2.5):
        params, info = m.program(cap=cap).best_solve()
        ref = Program(SRC_26, data={"cap": cap}).run("best")
        np.testing.assert_allclose(np.asarray(params["x"]),
                                   np.asarray(ref["x"]), atol=1e-8)


# ---------------------------------------------------------------- SEL-27

SRC_27 = "f = @[x: R, y: R] (x^2 - 1)^2 + y^2\nf via newton"


def test_compiled_saddle_is_not_converged(tmp_path):
    w = Program(SRC_27).run("f")
    assert not w.converged                      # (0, 0) is a saddle
    f = tmp_path / "sel27.py"
    f.write_text(compile_source(SRC_27, strict=True))
    m = load_module(f, "sel27")
    _, info = m.program().f_solve()
    assert info["converged"] is False           # the stacks agree
    assert "saddle" in info.get("note", "")


def test_curvature_verdict_is_single_sourced():
    from sel import _prelude, solvers
    assert solvers.curvature_verdict is _prelude.curvature_verdict


# ---------------------------------------------------------------- SEL-28

def test_local_selection_ignores_global_strategy():
    # the global fit's `start x: 5` names a variable the local fit lacks;
    # before the fix this crashed (or, with shared names, moved the answer)
    src = """
helper(c) = v where v = @[fit: R] (fit - c)^2
fit = @[x: R] (x + 1)^2
fit via newton start x: 5
out = helper(1.0)
"""
    p = Program(src)
    assert abs(float(p.eval("out")) - 1.0) < 1e-8
    assert abs(float(p.run("fit")["x"]) + 1.0) < 1e-8


def test_local_where_def_ignores_global_strategy():
    src = """
helper(c) = fit where fit = @[y: R] (y - c)^2
fit = @[x: R] (x + 1)^2
fit via newton start x: 0.99
out = helper(-1.01)
"""
    p = Program(src)
    assert abs(float(p.eval("out")) + 1.01) < 1e-8


def test_published_solutions_do_not_change_definitions():
    # c sums over the repeated index k; publishing a solved unknown named k
    # must not collapse the sum (the def means what it meant at birth)
    src = """
m = @[k: R] (k - 1)^2
m via newton
c[i: 0..2] = u[i, k] v[k] + 0 * m
"""
    u = np.arange(1.0, 10.0).reshape(3, 3)
    data = {"u": u, "v": np.ones(3)}
    p = Program(src, data=data)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p.run("m")
        after = np.asarray(p.eval("c"))
    np.testing.assert_allclose(after, [6.0, 15.0, 24.0])
    # the published solution is still reachable ad hoc
    assert abs(float(p.eval("k")) - 1.0) < 1e-8


def test_definitions_read_published_solutions_as_values():
    # the transport idiom: P is written in anticipation of the solve and
    # rebuilds the primal from the published duals -- a published name is a
    # value fallback, never an index binding
    src = """
fit = @+[f: [3]] f . a - 0.5 * ||f||^2
fit via lbfgs
P[i: 0..2] = f[i] * a[i]
"""
    a = np.array([1.0, 2.0, 3.0])
    p = Program(src, data={"a": a})
    w = p.run("fit")
    assert w.converged
    np.testing.assert_allclose(np.asarray(p.eval("P")), a * a, atol=1e-6)
