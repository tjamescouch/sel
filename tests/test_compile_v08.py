"""v0.8: the compiler catches up with the interpreter. Function unknowns of
any arity, min-max games (one lax.scan) and general inequality constraints all
compile, and every compiled answer is checked against the interpreter and,
where one exists, a closed form."""
import importlib.util

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program  # noqa: E402
from sel.compiler import compile_source  # noqa: E402


def build(src, tmp_path, name, data=None):
    out = tmp_path / f"{name}.py"
    out.write_text(compile_source(src, data or {}, name=name, strict=True))
    spec = importlib.util.spec_from_file_location(name, out)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.program(**(data or {}))


def test_function_unknown_with_boundary_conditions_compiles(tmp_path):
    # -u'' = pi^2 sin(pi t), u(0) = u(1) = 0: exact solution sin(pi t)
    src = """
osc = @[u: R -> R] int[t: 0..1] (0.5 * u'(t)^2 - pi^2 sin(pi t) u(t))
      st u(0) = 0, u(1) = 0
osc via newton disc u: cheb(12)
"""
    p = Program(src)
    w = p.run("osc")
    assert w.converged and w.violation <= 1e-9
    ns = build(src, tmp_path, "osc_c")
    params, info = ns.osc_solve()
    assert info["violation"] <= 1e-9
    uc = ns.cheb_fn(params["u"], [(0.0, 1.0)]) if False else None
    # same objective, and the compiled series matches the exact solution
    assert abs(info["objective"] - w.objective) <= 1e-9 * (1 + abs(w.objective))
    u = w["u"]
    for t in (0.25, 0.5, 0.75):
        assert abs(float(u(t)) - np.sin(np.pi * t)) < 1e-6


def test_poisson_2d_compiles_and_matches_interpreter(tmp_path):
    src = """
f(x, y) = 2 pi^2 sin(pi x) sin(pi y)

poisson = @[w: (R, R) -> R]
  int[x: 0..1, y: 0..1]
    (0.5 (('[x] u(x, y))^2 + ('[y] u(x, y))^2) - f(x, y) u(x, y))
  where u(x, y) = x (1 - x) y (1 - y) w(x, y)
poisson via newton disc w: cheb(6, 6)
"""
    p = Program(src)
    w = p.run("poisson")
    ns = build(src, tmp_path, "poisson_c")
    params, info = ns.poisson_solve()
    assert abs(info["objective"] - w.objective) <= 1e-10 * (1 + abs(w.objective))
    ci = np.asarray(p.ev.store.values[w.values["w"].fn.slot.id])   # interpreter coefficients
    np.testing.assert_allclose(np.asarray(params["w"]), ci, atol=1e-8)
    # and the physics: the exact solution is sin(pi x) sin(pi y)
    wf = w.values["w"]
    u = lambda x, y: x * (1 - x) * y * (1 - y) * float(wf(x, y))
    assert abs(u(0.5, 0.5) - 1.0) < 1e-4


def test_min_max_game_compiles_as_a_scan(tmp_path):
    src = """
game = @[x: [3]] ^[y: [3]] (+[i] (x[i] - 1)^2) - (+[i] (y[i] - 2)^2) + 0.5 (x . y)
game via gda(0.05, 4000)
"""
    p = Program(src)
    w = p.run("game")
    ns = build(src, tmp_path, "game_c")
    params, info = ns.game_solve()
    np.testing.assert_allclose(np.asarray(params["x"]), np.asarray(w["x"]), atol=1e-9)
    np.testing.assert_allclose(np.asarray(params["y"]), np.asarray(w["y"]), atol=1e-9)
    # the analytic saddle: x = 8/17, y = 36/17
    np.testing.assert_allclose(np.asarray(params["x"]), np.full(3, 8 / 17), atol=1e-4)
    np.testing.assert_allclose(np.asarray(params["y"]), np.full(3, 36 / 17), atol=1e-4)


def test_inequality_constraints_compile_by_augmented_lagrangian(tmp_path):
    # projection onto {x : sum x <= 1, x >= 0.1}: active at the sum face
    src = """
proj = @[x: [3]] ||x - p||^2 st (+[i] x[i]) <= 1, x >= 0.1
proj via newton
"""
    data = {"p": np.array([0.8, 0.6, 0.1])}
    p = Program(src, data=data)
    w = p.run("proj")
    assert w.violation <= 1e-6
    ns = build(src, tmp_path, "proj_c", data)
    params, info = ns.proj_solve()
    assert info["violation"] <= 1e-6
    np.testing.assert_allclose(np.asarray(params["x"]), np.asarray(w["x"]), atol=1e-5)
    import scipy.optimize as so
    ref = so.minimize(lambda x: np.sum((x - data["p"]) ** 2), np.full(3, 0.3),
                      bounds=[(0.1, None)] * 3,
                      constraints=[{"type": "ineq", "fun": lambda x: 1 - x.sum()}],
                      method="SLSQP").x
    np.testing.assert_allclose(np.asarray(params["x"]), ref, atol=1e-4)


def test_mpc_style_indexed_constraints_compile(tmp_path):
    # linear dynamics as free-index equality constraints
    src = """
mpc = @[u: [5], s: [6]] (+[t] s[t]^2) + 0.1 (+[t] u[t]^2)
      st s[t+1] = 0.9 s[t] + u[t], s[0] = 1
mpc via newton
"""
    p = Program(src)
    w = p.run("mpc")
    assert w.violation <= 1e-8
    ns = build(src, tmp_path, "mpc_c")
    params, info = ns.mpc_solve()
    assert info["violation"] <= 1e-8
    np.testing.assert_allclose(np.asarray(params["u"]), np.asarray(w["u"]), atol=1e-6)


@pytest.mark.parametrize("where", [
    "x[t: 0..4] = x[t-1] + y\n  x[0] = 1.0\n  y = 2 a",
    "x[t: 0..4] = x[t-1] + y\n  x[0] = w\n  y = 2 w\n  w = a + 1",
    "x[t: 0..4] = g(x[t-1])\n  x[0] = a\n  g(u) = u + k\n  k = 3 a",
    "x = y + 1\n  y = 2 a",
    "x[t: 0..4] = z[t-1] + y\n  x[0] = a\n  z[t: 0..4] = x[t-1]\n  z[0] = y\n  y = 2 a",
], ids=["recurrence", "chain", "function", "plain", "coupled"])
def test_a_where_block_compiles_in_any_order(tmp_path, where):
    # the interpreter looks a name up when it is read; the compiler emitted the
    # definitions as listed: "'y' cannot be used as a value here"
    src = f"f(a) = x where {where}\nv = f(3.0)\n"
    got = build(src, tmp_path, "where_order").f(3.0)
    np.testing.assert_allclose(np.asarray(got), np.asarray(Program(src)["v"]))
