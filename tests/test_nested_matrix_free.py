"""Above NESTED_DENSE_MAX unknowns a nested selection is solved and
differentiated by conjugate gradients on Hessian-vector products; the answers
are the dense ones."""
import numpy as np
import pytest

pytest.importorskip("jax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from sel import Program, _prelude  # noqa: E402
from sel.compiler import compile_source  # noqa: E402


def ridge(n, seed=0, rows=2):
    r = np.random.default_rng(seed)
    X, y = jnp.asarray(r.normal(size=(rows * n, n))), jnp.asarray(r.normal(size=rows * n))
    return lambda lam: lambda w: 0.5 * jnp.mean((X @ w - y) ** 2) + 0.5 * lam * (w @ w)


def logistic(n, seed=0):
    r = np.random.default_rng(seed)
    X = jnp.asarray(r.normal(size=(2 * n, n)))
    y = jnp.asarray(r.integers(0, 2, 2 * n) * 2.0 - 1)
    return lambda lam: lambda w: (jnp.mean(jnp.logaddexp(0.0, -y * (X @ w)))
                                  + 0.5 * lam * (w @ w))


def outer(make, n):
    def a(lam):
        w = _prelude.solve_implicit(make(lam), jnp.zeros(n))
        return jnp.sum(w[:5]) + 0.1 * (w @ w)
    return a


@pytest.mark.parametrize("problem", [ridge, logistic])
@pytest.mark.parametrize("n", [40, 90])
def test_dense_and_matrix_free_agree_on_both_sides_of_the_cutoff(problem, n, monkeypatch):
    a = outer(problem(n), n)
    monkeypatch.setattr(_prelude, "NESTED_DENSE_MAX", 60)        # 40 is dense, 90 is not
    v, g = jax.value_and_grad(a)(0.3)
    fwd = jax.jacfwd(a)(0.3)
    monkeypatch.setattr(_prelude, "NESTED_DENSE_MAX", 10 ** 9)
    v0, g0 = jax.value_and_grad(a)(0.3)
    assert float(v) == pytest.approx(float(v0), rel=1e-10)
    assert float(g) == pytest.approx(float(g0), rel=1e-7)          # reverse mode
    assert float(fwd) == pytest.approx(float(g0), rel=1e-7)        # forward mode


# 450 unknowns: over the cutoff. The inner problem is coupled and not quadratic.
BIG = """n = 450
s[i: 0..n-1] = sin(0.7 i)
b(t) = @[z: [n]] (+[i] (cosh(z[i] - s[i]) + t z[i]^2)) + 0.5 (+[i] z[i])^2 / n
b via newton
a = @[t: R] (||b(t)||^2 - 20)^2 + 0.01 (t - 1)^2
a via newton start t: 1.0
"""


def test_the_interpreter_and_the_compiled_program_agree_above_the_cutoff():
    w = Program(BIG).run("a")
    ns = {"__name__": "compiled"}
    exec(compile_source(BIG, strict=True), ns)
    params, info = ns["program"]().a_solve()
    assert w.converged and info["converged"]
    assert float(params["t"]) == pytest.approx(float(w["t"]), abs=1e-7)
    assert info["objective"] == pytest.approx(w.objective, abs=1e-8)
    # and it is the answer a dense inner solve gives
    t = float(w["t"])
    f = lambda z: (jnp.sum(jnp.cosh(z - jnp.sin(0.7 * jnp.arange(450.0))) + t * z ** 2)
                   + 0.5 * jnp.sum(z) ** 2 / 450)
    z = _prelude._descent_root(f, jax.grad(f), jnp.zeros(450))
    assert (float(z @ z) - 20) ** 2 + 0.01 * (t - 1) ** 2 == pytest.approx(w.objective, abs=1e-8)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_two_thousand_ridge_weights_converge_in_a_few_steps(seed):
    """Without the rounding slack in the line search, two of three such
    problems stalled until the 40-step limit."""
    f = ridge(2000, seed)(0.1)
    z, steps = jax.jit(lambda x: _prelude._descent_steps(f, jax.grad(f), x, True))(jnp.zeros(2000))
    assert int(steps) <= 12
    assert float(jnp.linalg.norm(jax.grad(f)(z))) < 1e-10


def test_a_gauge_direction_gets_the_minimum_norm_answer_from_zero():
    p = jnp.asarray(np.random.default_rng(0).dirichlet(np.ones(30)))
    f = lambda z: jax.scipy.special.logsumexp(z) - p @ z        # flat along z + c
    z = _prelude._descent_root(f, jax.grad(f), jnp.zeros(30), True)
    want = jnp.log(p) - jnp.mean(jnp.log(p))
    assert abs(float(jnp.sum(z))) < 1e-9
    assert np.allclose(z, want, atol=1e-7)


@pytest.mark.parametrize("cond", [1e5, 1e6])
def test_an_ill_conditioned_problem_converges_or_is_reported(cond):
    """At 1e5 the 200 CG steps a Newton step is allowed are enough; at 1e6
    they are not, the 40 Newton steps run out, and the solve says so."""
    n = 450
    r = np.random.default_rng(0)
    q = jnp.asarray(np.linalg.qr(r.normal(size=(n, n)))[0])
    e = jnp.asarray(np.logspace(0, np.log10(cond), n))
    c = jnp.asarray(r.normal(size=n))
    f = lambda z: 0.5 * (q.T @ z) @ (e * (q.T @ z)) - c @ z

    def objective(params, cx):        # the outer problem is already solved at t = 1
        return (params["t"] - 1.0) ** 2 + 0.0 * jnp.sum(_prelude.solve_implicit(f, jnp.zeros(n)))

    _, info = _prelude.solve("newton", objective, {"t": jnp.asarray(1.0)})
    error = float(jnp.abs(_prelude.solve_implicit(f, jnp.zeros(n)) - q @ ((q.T @ c) / e)).max())
    if info["converged"]:
        assert "inner" not in info and error < 1e-9
    else:
        assert "did not converge" in info["inner"]
    assert info["converged"] == (cond == 1e5)


def test_cg_solves_a_positive_definite_system():
    r = np.random.default_rng(0)
    m = r.normal(size=(30, 30))
    h, b = jnp.asarray(m @ m.T + 30 * np.eye(30)), jnp.asarray(r.normal(size=30))
    x = _prelude._cg_direction(lambda v: h @ v, b, 1e-12, 300)
    assert np.allclose(x, np.linalg.solve(h, b), rtol=1e-9, atol=1e-12)


def test_cg_stops_at_negative_curvature_with_what_it_had():
    h = jnp.diag(jnp.array([1.0, 2.0, -3.0]))
    hv = lambda v: h @ v
    assert np.array_equal(_prelude._cg_direction(hv, jnp.array([0.0, 0.0, 1.0]), 1e-12, 50),
                          np.zeros(3))                          # the first direction fails
    x = _prelude._cg_direction(hv, jnp.array([1.0, 1.0, 1e-3]), 1e-12, 50)
    assert np.all(np.isfinite(x)) and float(x @ (h @ x)) > 0    # the last good iterate
