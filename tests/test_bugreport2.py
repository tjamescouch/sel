"""Regressions for the second bug report (2026-12-15): equivalent programs
must agree. Each test is the report's reproduction, condensed: caching by
source text (SEL-1, SEL-6), inner and compiled solves landing on the wrong
stationary point (SEL-2, SEL-3), overrides and sidecars not reaching
dependents (SEL-4, SEL-9), correlated draws (SEL-5), leaking windowed splits
(SEL-7), dishonest derivative-free verdicts (SEL-8), helpers hiding scans
(SEL-11), compiled index checks (SEL-12), shadowed indices (SEL-13), integer
and slice surprises (SEL-14), and the exponent parse (SEL-15)."""
import types
import warnings

import numpy as np
import pytest

pytest.importorskip("jax")

from sel import Program, SelError, parse_expr  # noqa: E402
from sel.compiler import CompileError, compile_source  # noqa: E402
from sel.printer import to_ascii  # noqa: E402


def compiled_module(src, data=None):
    m = types.ModuleType("m")
    exec(compile(compile_source(src, data), "generated", "exec"), m.__dict__)
    return m.program(**(data or {}))


def test_sel1_fast_integral_verdict_not_shared_across_integrands():
    SRC = """
I(f)    = int[x: 0..1, y: 0..1] f(x, y)
g(x, y) = x y
h(x, y) = ||x - 1/2|| y
tot     = I(g)
fit     = @[a: R] (a - I(h))^2
"""
    p = Program(SRC)
    assert float(p.eval("tot")) == pytest.approx(0.25, abs=1e-6)
    w = p.run("fit")                       # the verdict for I(g) must not cover I(h)
    assert float(w["a"]) == pytest.approx(0.1251, abs=1e-3)


def test_sel2_inner_selection_finds_the_minimum_not_any_root():
    SRC = """
R(a) = @[z: R] (z^2 - 1)^2 + 0.5 a z
out  = @[a: R] (R(a) + 1)^2 + (a - 1)^2
"""
    w = Program(SRC).run("out")
    assert w.converged
    assert float(w["a"]) == pytest.approx(0.997, abs=5e-3)
    assert float(w.objective) == pytest.approx(0.0033, abs=1e-3)
    ns = compiled_module(SRC)
    params, info = ns.out_solve()
    assert float(np.asarray(params["a"])) == pytest.approx(0.997, abs=5e-3)


def test_sel3_compiled_equality_constraints_descend():
    SRC = "f = @[x: [2]] (x[0]^2 - 1)^2 + 0.3 x[0] + x[1]^2 st x[1] = 0.5"
    w = Program(SRC).run("f")
    params, info = compiled_module(SRC).f_solve()
    assert info["converged"]
    assert info["objective"] == pytest.approx(float(w.objective), abs=1e-6)
    assert np.allclose(np.asarray(params["x"]), np.asarray(w["x"]), atol=1e-5)


def test_sel4_override_and_sidecar_reach_dependent_definitions():
    r = np.random.default_rng(0)
    X = r.normal(size=(20, 2))
    y = X @ np.array([1.0, 2.0])
    SRC = "fit  = @ ||y - X ?w||^2\npred = X fit\nerr  = ||y - pred||"
    p = Program(SRC, {"X": X, "y": y})
    w = p.run("fit", via="sgd(0.0001, 1)")       # deliberately poor
    true_err = float(np.linalg.norm(y - X @ np.asarray(w["w"])))
    assert float(p.eval("err")) == pytest.approx(true_err, rel=1e-6)
    p.run("fit")                                  # an honest re-run updates them again
    assert float(p.eval("err")) < 1e-9

    p = Program(SRC, {"X": X, "y": y}, config={"fit": {"via": "sgd(0.0001, 1)"}})
    w = p.run("fit")
    assert "sgd" in w.method
    assert float(p.eval("err")) == pytest.approx(
        float(np.linalg.norm(y - X @ np.asarray(w["w"]))), rel=1e-6)


def test_sel5_separate_draws_are_independent():
    SRC = """
P    = %[a] z[a]
a    = draw(P, 1000)
b    = draw(P, 1000)
same = (+[i] (a[i] = b[i])) / 1000
"""
    frac = float(Program(SRC, {"z": np.zeros(10)}).eval("same"))
    assert 0.05 < frac < 0.2                      # ~0.1 for independent uniforms


def test_sel6_noise_shape_is_per_binding_not_per_source_text():
    SRC = """
f(w) = E[z ~ N] (sum(w + z))^2
a    = f(1.0)
b    = f(zeros(4))
"""
    p = Program(SRC, samples=20000)
    p.eval("a")                                   # must not pin z to a scalar
    assert float(p.eval("b")) == pytest.approx(4.0, abs=0.5)


def test_sel7_windowed_split_leaks_no_targets():
    p = Program("D = windows(C, 12)\nDtr = train(D, 0.9)\nDte = test(D, 0.9)",
                {"C": np.arange(20000, dtype=np.int32)})
    seen = set(np.asarray(p["Dtr"].arrays[1]).ravel().tolist())
    test = np.asarray(p["Dte"].arrays[1]).ravel()
    assert not any(t in seen for t in test)


def test_sel8_derivative_free_verdicts_are_honest():
    SRC = "f = @[x: R] x^2 st x >= 1, x <= 0"    # infeasible
    for via in ("grid(linspace(-1, 2, 31))", "nelder"):
        w = Program(SRC).run("f", via=via)
        assert not w.converged and w.reason == "constraints"
    w = Program("f = @[x: R] x - log(x)").run("f", via="grid(linspace(-1, 3, 41))")
    assert w.converged and w.reason == "search"
    assert float(w["x"]) == pytest.approx(1.0, abs=1e-6)  # not the NaN at x = -1


def test_sel9_compiled_code_uses_the_sidecar(tmp_path):
    import sel
    from sel.compiler import compile_file
    r = np.random.default_rng(0)
    X = r.normal(size=(20, 2))
    data = {"X": X, "y": X @ np.array([1.0, 2.0])}
    path = tmp_path / "m.sel"
    path.write_text("fit = @ ||y - X ?w||^2\n")
    (tmp_path / "m.sel.yaml").write_text("fit:\n  via: sgd(0.0001, 1)\n")
    p = sel.load(str(path), data)
    assert "sgd" in p.run("fit").method
    assert "sgd" in p.edit(fit="fit = @ ||y - X ?w||^2").run("fit").method
    assert "solve('sgd'" in compile_file(str(path), data)


def test_sel11_helpers_hide_nothing_from_the_scans():
    body = "int[t: 0..2] (u'(t) - u(t))^2"
    tail = " st u(0) = 1\nosc via lsq disc u: cheb(16)"
    inline = Program(f"osc = @[u: R -> R] {body}{tail}").run("osc")
    helper = Program(f"J(u) = {body}\nosc = @[u: R -> R] J(u){tail}").run("osc")
    assert (helper["u"].fn.a, helper["u"].fn.b) == (inline["u"].fn.a, inline["u"].fn.b) == (0.0, 2.0)

    body = "int[t: 0..1] (a - 200 sin(400 t)^2)^2"
    for src in (f"f = @[a: R] {body}", f"J(a) = {body}\nf = @[a: R] J(a)"):
        w = Program(src).run("f")
        assert not w.converged and "under-resolved" in w.note

    for src in ("f = @[x: R] abs(x) + x^2", "h(z) = abs(z)\nf = @[x: R] h(x) + x^2"):
        assert "not smooth" in Program(src).run("f").note


def test_sel12_compiled_code_checks_indices():
    with pytest.raises(CompileError, match="out of bounds"):
        compile_source("a = v[7]", {"v": np.arange(5.0)}, strict=True)
    ns = compiled_module("s = +[i] a[i] b[i]", {"a": np.ones(5), "b": np.ones(3)})
    with pytest.raises(ValueError, match="ranges over"):
        ns.s()
    assert compiled_module("s = +[i] a[i] b[i]",
                           {"a": np.ones(5), "b": np.ones(5)}).s() == 5.0


def test_sel13_shadowed_contraction_index_warns():
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    x = np.ones(3)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = Program("y[i] = A[i, j] x[j]", {"A": A, "x": x, "j": 2}).eval("y")
    assert np.allclose(out, [3.0, 6.0])           # fixed-index reading, as documented
    assert any("also a defined name" in str(w.message) for w in rec)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = Program("y[i] = A[i, j] x[j]", {"A": A, "x": x}).eval("y")
    assert np.allclose(out, [6.0, 15.0]) and not rec


def test_sel14_integers_widen_and_negative_slices_work():
    p = Program("a = X - 5\nb = X + X", {"X": np.array([1, 200], np.uint8)})
    assert np.array_equal(p.eval("a"), [-4, 195])
    assert np.array_equal(p.eval("b"), [2, 400])
    assert np.array_equal(Program("a = v[-3..-1]", {"v": np.arange(5.0)}).eval("a"),
                          [2.0, 3.0, 4.0])


def test_sel15_negative_exponents_bind_tight():
    assert to_ascii(parse_expr("10^-3 x")) == "10^(-3) x"
    p = Program("a = 10^-3 x\nb = 10^3 x", {"x": 2.0})
    assert float(p.eval("a")) == pytest.approx(0.002)
    assert float(p.eval("b")) == pytest.approx(2000.0)
    # explicit parentheses keep the other reading
    assert float(Program("a = 10^(-3 x)", {"x": 2.0}).eval("a")) == pytest.approx(1e-6)


def test_grid_verdict_cache_is_stable_across_iterates():
    # the SEL-1 fingerprint keys the separable-grid verdict by what the
    # integrand's free names are bound to; a where-block helper is a fresh
    # Closure on every objective evaluation, so keying it by object id missed
    # the cache on every solver iterate and pushed the integral down the slow
    # entangled path (the report3 15x time / 10x memory blowup). The key must
    # be structural: one integral, one cache entry, however often it is hit.
    p = Program("""
energy = @[v: (R, R) -> R]
  int[x: 0..1, y: 0..1] ((('[x] q(x, y))^2 + ('[y] q(x, y))^2) / 2 - q(x, y))
  where q(x, y) = x * (1 - x) * y * (1 - y) * v(x, y)
energy via newton disc v: cheb(5, 5)
""")
    w = p.run("energy")
    assert w.converged
    grid_keys = [k for k in p.ev.grid_ok]
    assert len(grid_keys) <= 2, f"grid verdict cache grew per iterate: {len(grid_keys)} entries"
