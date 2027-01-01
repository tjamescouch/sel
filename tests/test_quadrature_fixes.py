"""Regression tests for quadrature cache, bounds, domains, and compiled requad."""
import importlib.util

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program, SelError  # noqa: E402
from sel.compiler import compile_source  # noqa: E402


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_eval_before_solve_does_not_freeze_the_default_quadrature():
    src = """
s = int[t: 0..1] t^4
fit = @[x: R] (x - s)^2
fit via newton quad 2
"""
    p = Program(src)
    assert abs(float(p.eval("s")) - 0.2) < 1e-12
    w = p.run("fit")
    assert abs(float(w["x"]) - 7 / 36) < 1e-12
    assert abs(float(p.eval("s")) - 0.2) < 1e-12


def test_eval_before_solve_still_lets_requad_see_a_singular_integral():
    src = """
s = int[t: 0..1] 1/sqrt(t)
fit = @[x: R] (x - s)^2
fit via newton
"""
    p = Program(src)
    p.eval("s")
    w = p.run("fit")
    assert w.converged is False
    assert "under-resolved quadrature" in w.caveats
    assert w.certified is False


def test_quad_n_after_eval_matches_a_fresh_solve():
    src = """
s = int[t: 0..1] sqrt(t)
fit = @[x: R] (x - s)^2
fit via newton quad 3
"""
    fresh = Program(src).run("fit")
    p = Program(src)
    p.eval("s")
    after = p.run("fit")
    assert abs(float(fresh["x"]) - float(after["x"])) < 1e-12
    assert fresh.converged is False and after.converged is False


def test_compiled_solve_refuses_an_under_resolved_integral(tmp_path):
    src = "fit = @[x: R] (x - int[t: 0..1] sqrt(t))^2\nfit via newton quad 3"
    interp = Program(src).run("fit")
    assert interp.converged is False
    code = compile_source(src, strict=True)
    path = tmp_path / "quad_requad.py"
    path.write_text(code)
    m = load_module(path, "quad_requad")
    _, info = m.program().fit_solve()
    assert info["converged"] is False
    assert "under-resolved quadrature" in info.get("caveats", [])


def test_reversed_integral_is_not_a_function_domain():
    src = """
fit = @[v: R -> R] int[x: 1..0] (v(x) - x)^2
fit via newton disc v: cheb(4)
"""
    with pytest.raises(SelError, match="empty"):
        Program(src).run("fit")


def test_infinite_integral_limits_are_refused():
    with pytest.raises(SelError, match="finite"):
        Program("a = int[x: 0..inf] exp(-x)").eval("a")
    with pytest.raises(SelError, match="finite"):
        Program("""
fit = @[v: R -> R] int[x: 0..inf] (v(x) - exp(-x))^2
fit via newton disc v: cheb(4)
""").run("fit")


@pytest.mark.parametrize("via, match", [
    ("newton quad 0", "quad must be a whole number"),
    ("newton quad -4", "quad must be a whole number"),
    ("newton quad 2.7", "quad must be a whole number"),
    ("newton samples 0", "samples must be a whole number"),
])
def test_quad_and_samples_must_be_whole_and_positive(via, match):
    with pytest.raises(SelError, match=match):
        Program(f"e = @[x: R] x^2\ne via {via}").run("e")


def test_quad_one_is_allowed_and_requad_can_still_flag_it():
    w = Program("e = @[x: R] int[t: 0..1] (x - t)^2\ne via newton quad 1").run("e")
    assert w.converged is False
    assert "under-resolved quadrature" in w.caveats
