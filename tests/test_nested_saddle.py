"""A nested selection's forward solve stops on a minimum, not on a saddle, and
a nested solve that stops short is reported by the compiled program too."""
import numpy as np
import pytest

pytest.importorskip("jax")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from sel import Program, _prelude  # noqa: E402
from sel.compiler import compile_source  # noqa: E402

# two wells in each of z[0] and z[1]. From z[0] near 0 the old step went to
# the maximum between the wells of z[0], near 0.1: a saddle of b. The minimum
# downhill of every start below has z[0] near -1.05, where a is 0.0022; on
# the saddle a is 1.2 and its best t is 0.888.
SADDLE = """b(t) = @[z: [2]] (z[0]^2 - 1)^2 / 4 + (z[1]^2 - 1)^2 / 4 + 0.1 t (z[0] - z[1])
b via newton start z: {}
a = @[t: R] (b(t)[0] + 1)^2 + (t - 1)^2
a via newton start t: 1.1
"""
STARTS = ["[0.01, 0.9]", "[0.01, -1.2]", "[0.05, 2.0]"]
T_BEST = 0.99796194

# the inner Newton step is 1e86 long and no backtrack shortens it enough
STUCK = """b(t) = @[z: R] log(cosh(z - 100 t))
b via newton
a = @[t: R] (b(t) - 1)^2 + (t - 1)^2
a via newton start t: 1.0
"""


def wells(t):
    return lambda z: ((z[0] ** 2 - 1) ** 2 / 4 + (z[1] ** 2 - 1) ** 2 / 4
                      + 0.1 * t * (z[0] - z[1]))


def compiled(source):
    ns = {"__name__": "compiled"}
    exec(compile_source(source, strict=True), ns)
    return ns["program"]().a_solve()


@pytest.mark.parametrize("start", STARTS)
def test_the_compiled_program_differentiates_at_a_minimum(start):
    params, info = compiled(SADDLE.format(start))
    assert float(params["t"]) == pytest.approx(T_BEST, abs=1e-6)
    assert info["converged"] and info["objective"] < 0.01 and "inner" not in info


@pytest.mark.parametrize("start", STARTS)
def test_the_interpreter_differentiates_at_a_minimum(start):
    w = Program(SADDLE.format(start)).run("a")
    assert float(w["t"]) == pytest.approx(T_BEST, abs=1e-6)


@pytest.mark.parametrize("start", [[0.01, 0.9], [0.01, -1.2], [0.05, 2.0]])
@pytest.mark.parametrize("t", [0.5, 1.0])
def test_the_root_has_a_positive_definite_hessian(start, t):
    f = wells(t)
    z = _prelude.solve_implicit(f, jnp.array(start))
    assert float(z[0]) < 0
    assert float(jnp.linalg.norm(jax.grad(f)(z))) < 1e-9
    assert np.linalg.eigvalsh(np.asarray(jax.hessian(f)(z))).min() > 1.0


def test_the_direction_is_the_newton_step_where_the_hessian_is_positive():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(6, 6))
    h, g = jnp.asarray(m @ m.T + np.eye(6)), jnp.asarray(rng.normal(size=6))
    d = _prelude._descent_direction(h, g)
    assert np.allclose(d, np.linalg.solve(h, g), rtol=1e-10, atol=1e-12)


def test_the_direction_goes_downhill_along_negative_curvature():
    h, g = jnp.diag(jnp.array([2.0, -4.0])), jnp.array([1.0, 1.0])
    assert np.allclose(_prelude._descent_direction(h, g), [0.5, 0.25])
    assert np.allclose(_prelude._min_norm(h, g), [0.5, -0.25])    # the tangent solve keeps the sign


def test_the_direction_is_zero_along_a_null_direction():
    v = np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
    h = jnp.asarray(np.eye(3) - np.outer(v, v))                  # a gauge: flat along v
    d = _prelude._descent_direction(h, jnp.array([1.0, 2.0, 4.0]))
    assert abs(float(d @ v)) < 1e-12


def test_a_nested_solve_that_stops_short_is_said_by_the_compiled_program():
    _, info = compiled(STUCK)
    assert not info["converged"]
    assert "a nested selection did not converge: gradient norm 1.00e+00" in info["inner"]


def test_and_by_the_interpreter():
    assert not Program(STUCK).run("a").converged
