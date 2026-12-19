"""A certified constrained optimum must satisfy complementary slackness.

The augmented Lagrangian's outer loop used to stop as soon as the constraints
held, and its gradient test could pass where a constraint with a nonzero
multiplier was not tight. A feasible point short of the optimum was certified.
A refusal is allowed here; a wrong certificate is not.
"""
import numpy as np
import pytest

pytest.importorskip("jax")
so = pytest.importorskip("scipy.optimize")

import sel  # noqa: E402
from sel import _prelude  # noqa: E402


def _random_programs(seed, count, n, m):
    rng = np.random.default_rng(seed)
    while count:
        c = np.round(rng.normal(0, 1, n), 1)
        A = np.round(rng.normal(0, 1, (m, n)), 1)
        b = np.round(rng.uniform(0, 1, m), 1)
        r = so.linprog(c, A_ub=A, b_ub=b, bounds=(0, 1))
        if r.status == 0:
            count -= 1
            yield c, A, b, r.fun


def _compiled(c, A, b):
    import jax.numpy as jnp
    x, info = _prelude.solve_al(lambda z: c @ z, None,
                                lambda z: jnp.concatenate([A @ z - b, -z, z - 1]),
                                np.zeros(c.size))
    return bool(info["converged"]), float(c @ x)


def _interpreted(c, A, b):
    w = sel.Program(f"w = @[x: [{c.size}]] c . x\n  st A x <= b, x >= 0, x <= 1\n"
                    "w via newton\n", data=dict(A=A, b=b, c=c)).run("w")
    return w.certified, float(w.objective)


@pytest.mark.parametrize("solve", [_interpreted, _compiled])
def test_random_linear_programs_are_solved_or_refused(solve):
    right = 0
    for c, A, b, best in _random_programs(8, 40, 8, 4):
        certified, got = solve(c, A, b)
        assert not certified or abs(got - best) < 1e-5 * (1 + abs(best)), (c, A, b)
        right += certified
    assert right >= 25          # honest, and still useful


def test_a_small_linear_program_is_not_certified_short_of_its_optimum():
    c = np.array([0.3, -1.0, 1.2, -0.8])
    A = np.array([[-1.3, 2.1, -0.1, -1.2], [1.9, -0.3, 1.1, -0.8],
                  [-0.2, -1.7, -1.9, -1.0]])
    b = np.array([0.6, 0.6, 0.6])
    best = so.linprog(c, A_ub=A, b_ub=b, bounds=(0, 1)).fun      # -1.7308
    w = sel.Program("w = @[x: [4]] c . x\n  st A x <= b, x >= 0, x <= 1\n"
                    "w via newton\n", data=dict(A=A, b=b, c=c)).run("w")
    # an honest refusal is fine; a certificate at -1.2890 is not
    assert not w.certified or abs(float(w.objective) - best) < 1e-6


def test_idle_trades_are_not_certified_above_zero():
    """Currency arbitrage: x[i, i] only costs money, so it must be zero."""
    Q = np.array([[1, 0.90891, 0.787165, 149.194],
                  [1.09978, 1, 0.870039, 164.081],
                  [1.26962, 1.14824, 1, 189.42],
                  [0.00669732, 0.00608727, 0.00527185, 1]])
    worth = np.array([1, 1.10, 1.27, 0.0067])
    G = Q * worth / worth[:, None]
    np.fill_diagonal(G, 0.0)
    w = sel.Program("o = [1, 1, 1, 1]\n"
                    "t = ^[x: [4, 4]] +[i, j] (G[i, j] - 1) x[i, j]\n"
                    "  st o (G * x) - x o >= 0, x >= 0, x <= 1\n"
                    "t via newton\n", data={"G": G}).run("t")
    idle = np.diag(np.asarray(w["x"]))
    assert not w.certified or np.max(np.abs(idle)) < 1e-6
