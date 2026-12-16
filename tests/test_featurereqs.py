"""Feature requests from the denoise/vortex/blowup/nls3d builds: chained
solvers (via a >> b), ':' whole-axis slicing, select(cond, a, b), and
comma-separated start bindings -- each held to interpreter/compiler agreement."""
import types

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import sel  # noqa: E402
from sel.compiler import compile_source  # noqa: E402
from sel.parser import parse  # noqa: E402
from sel.printer import to_ascii  # noqa: E402
from sel.values import SelError  # noqa: E402


def compiled(src, data=None):
    m = types.ModuleType("m")
    exec(compile(compile_source(src, data or {}), "generated", "exec"), m.__dict__)
    return m.program(**(data or {}))


# ---------------------------------------------------------------- via a >> b

CHAIN = """
D = data(X, Y)
m = @[a: R, b: R] E[(x, y) ~ D] (a x + b - y)^2
m via adam(0.05, 150) >> newton
"""


def chain_data():
    X = np.linspace(0, 1, 50)
    return {"X": X, "Y": 2.0 * X + 0.5}


def test_chain_polishes_adam_to_machine_precision():
    p = sel.Program(CHAIN, data=chain_data())
    w = p.run("m")
    # adam alone ends on a step budget (converged None, objective ~1e-5);
    # the chained newton stage turns that into a convergence proof
    assert w.converged is True
    assert w.objective < 1e-25
    assert float(np.asarray(w["a"])) == pytest.approx(2.0, abs=1e-12)
    assert float(np.asarray(w["b"])) == pytest.approx(0.5, abs=1e-12)


def test_chain_compiles_to_the_same_answer():
    data = chain_data()
    w = sel.Program(CHAIN, data=data).run("m")
    params, info = compiled(CHAIN, data).m_solve()
    assert info["converged"] is True
    assert float(info["objective"]) == pytest.approx(w.objective, abs=1e-25)
    assert float(params["a"]) == pytest.approx(float(np.asarray(w["a"])), abs=1e-12)


def test_chain_from_a_cold_start_on_a_curved_valley():
    src = ("m = @[a: R, b: R] (a-2)^2 + 10 (b - a^2)^2\n"
           "m via lbfgs(60) >> newton start a: -1.5, b: 2.0")
    w = sel.Program(src).run("m")
    params, info = compiled(src).m_solve()
    assert w.converged is True and info["converged"] is True
    assert float(params["a"]) == pytest.approx(float(np.asarray(w["a"])), abs=1e-12)
    assert float(params["b"]) == pytest.approx(float(np.asarray(w["b"])), abs=1e-12)


def test_chain_refuses_derivative_free_stages():
    with pytest.raises(SelError, match="chained"):
        sel.Program("m = @[a: R] (a-1)^2\nm via nelder >> newton").run("m")


# ---------------------------------------------------------------- newton(n)

def test_newton_takes_an_iteration_budget():
    src = "m = @[a: R] (a^2 - 2)^2\nm via newton(80) start a: 1.0"
    w = sel.Program(src).run("m")
    assert w.converged is True
    assert float(w.value) == pytest.approx(np.sqrt(2.0), abs=1e-10)
    params, info = compiled(src).m_solve()
    assert info["converged"] is True
    assert float(params["a"]) == pytest.approx(np.sqrt(2.0), abs=1e-10)


def test_steps_on_newton_points_at_the_argument_form():
    with pytest.raises(SelError, match=r"newton\(80\)"):
        sel.Program("m = @[a: R] (a-1)^2\nm via newton steps 80").run("m")


# ---------------------------------------------------------------- ':' slicing

def test_colon_slices_whole_axes():
    u = np.arange(16.0).reshape(4, 4)
    p = sel.Program("u : [4, 4]\nd = u[1..3, :] - u[0..2, :]\ne = u[:, 2]\nf = u[:]",
                    data={"u": u})
    assert np.asarray(p.eval("d")).shape == (3, 4)
    assert (np.asarray(p.eval("d")) == 4.0).all()          # row difference of arange
    assert np.asarray(p.eval("e")).tolist() == [2.0, 6.0, 10.0, 14.0]
    assert (np.asarray(p.eval("f")) == u).all()


def test_colon_slices_compile_identically():
    u = np.arange(16.0).reshape(4, 4)
    src = "u : [4, 4]\nd = u[1..3, :] - u[0..2, :]\nq = sum(d) + sum(u[:, 2])"
    pi = float(sel.Program(src, data={"u": u}).eval("q"))
    assert float(compiled(src, {"u": u}).q()) == pi


def test_colon_prints_and_reparses():
    (stmt,) = parse("d = u[1..3, :] - u[:, 2]")
    (again,) = parse(to_ascii([stmt]))
    assert again == stmt


def test_colon_differences_inside_an_objective():
    # the denoise use: forward differences written inline, no Python matrices
    g = np.array([0.0, 1.0, 4.0, 9.0, 16.0])
    src = ("g : [5]\n"
           "m = @[x: [5]] sum((x - g)^2) + 0.1 sum((x[1..4] - x[0..3])^2)")
    w = sel.Program(src, data={"g": g}).run("m")
    assert w.converged is True
    params, info = compiled(src, {"g": g}).m_solve()
    assert info["converged"] is True
    assert np.allclose(np.asarray(params["x"]), np.asarray(w.value), atol=1e-10)


# ---------------------------------------------------------------- select

def test_select_is_a_safe_conditional():
    r = np.array([0.5, 1.0, 3.0])
    p = sel.Program("r : [3]\nh = select(r <= 1.0, r^2 / 2, r - 0.5)", data={"r": r})
    assert np.asarray(p.eval("h")).tolist() == [0.125, 0.5, 2.5]


def test_select_masks_the_unchosen_branch():
    # mask arithmetic (c * sqrt(r) + ...) would be NaN at r = -1; select is not
    r = np.array([4.0, -1.0])
    src = "r : [2]\ns = select(r >= 0.0, sqrt(abs(r)), 0.0 r)\nq = sum(s)"
    p = sel.Program(src, data={"r": r})
    assert np.asarray(p.eval("s")).tolist() == [2.0, 0.0]
    assert float(compiled(src, {"r": r}).q()) == 2.0


def test_huber_via_select_optimises_cleanly():
    g = np.array([0.0, 0.1, 5.0])            # one impulse outlier
    src = ("g : [3]\n"
           "m = @[x: R] sum(select(abs(x - g) <= 1.0, (x - g)^2 / 2, abs(x - g) - 0.5))")
    w = sel.Program(src, data={"g": g}).run("m")
    assert w.converged is True
    # the stationary point of the Huber sum: 2x - 0.1 - 1 = 0, far from the
    # squared-loss mean 1.7 the outlier would otherwise drag the fit to
    assert float(w.value) == pytest.approx(0.55, abs=1e-8)


# ---------------------------------------------------------------- start a: .., b: ..

def test_comma_separated_starts():
    src = "m = @[a: R, b: R] (a-2)^2 + (b-3)^2\nm via newton start a: 1.8, b: 2.5"
    w = sel.Program(src).run("m")
    assert w.converged is True
    assert float(np.asarray(w["a"])) == pytest.approx(2.0)
    assert float(np.asarray(w["b"])) == pytest.approx(3.0)


def test_compiled_start_values_are_honoured():
    # from a: 1.0 newton must find sqrt(2), not sit on the saddle at 0
    src = "m = @[a: R] (a^2 - 2)^2\nm via newton start a: 1.0"
    params, info = compiled(src).m_solve()
    assert info["converged"] is True
    assert float(params["a"]) == pytest.approx(np.sqrt(2.0), abs=1e-10)
