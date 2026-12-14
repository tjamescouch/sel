"""Bug report 3: an ill-conditioned basis is not a flat objective. The
Dirichlet energy on a bubble-times-Chebyshev basis is strictly convex (its
Hessian is K(x)M(y)M(z) + M(x)K(y)M(z) + M(x)M(y)K(z), positive definite at
every n -- checkable independently of SEL), yet its eigenvalue ratio falls
below any fixed tolerance as resolution grows. The verdict must confirm the
minimum (by Jacobi scaling, or by asking the objective along the softest
direction), and must never claim the minimiser is not unique."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")

from sel import Program  # noqa: E402

DIRICHLET = """
f(x, y, z) = exp(-((x - 0.5)^2 + (y - 0.5)^2 + (z - 0.5)^2) / 0.01)

energy = @[v: (R, R, R) -> R]
  int[x: 0..1, y: 0..1, z: 0..1]
    ((('[x] p(x, y, z))^2 + ('[y] p(x, y, z))^2 + ('[z] p(x, y, z))^2) / 2
     - f(x, y, z) * p(x, y, z))
  where p(x, y, z) = x * (1 - x) * y * (1 - y) * z * (1 - z) * v(x, y, z)
energy via newton disc v: cheb({n}, {n}, {n})
"""


@pytest.mark.parametrize("n", [10, 16])
def test_conditioned_definite_hessian_is_never_called_singular(n):
    # n=10 clears the scaled round-off tolerance; n=16 lands in the grey zone
    # and the directional test must confirm the minimum
    w = Program(DIRICHLET.format(n=n)).run("energy")
    assert w.converged
    assert "not unique" not in w.note
    assert "strict" in w.note or "rises along its softest direction" in w.note
    assert "saddle" not in w.note


def test_epsilon_converged_gauge_minimum_is_not_a_saddle():
    # at a solved low-rank factorisation the gauge directions give slightly
    # negative numerical eigenvalues; the directional test must not call that
    # a saddle (the objective rises along the straight line)
    A = np.random.default_rng(11).normal(size=(4, 2)) @ \
        np.random.default_rng(12).normal(size=(2, 3))
    w = Program("mf = @[U: [4, 2], V: [2, 3]] ||A - U V||^2\nmf via lbfgs seeds 0..3",
                data=dict(A=A)).run("mf")
    assert w.objective < 1e-8
    assert "saddle" not in w.note
