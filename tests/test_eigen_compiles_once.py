"""via eigen assembles its matrices from the objective and the constraints.
Each must be evaluated inside a compiled function: called eagerly, every
operation in them compiles on its own (506 compilations and 20 of 30 seconds
for a 32-unknown program in the convection report)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                   # noqa: E402

from sel.solvers.eigen import eigen_solve                 # noqa: E402


def test_the_objective_and_constraints_are_never_called_eagerly():
    rng = np.random.default_rng(0)
    M = rng.standard_normal((6, 6))
    A, B = jnp.asarray(M + M.T), jnp.asarray(M @ M.T + 6 * np.eye(6))
    eager = {"F": 0, "REQ": 0}

    def F(v):
        eager["F"] += not isinstance(v, jax.core.Tracer)
        return 0.5 * v @ (A @ v)

    def REQ(v):
        eager["REQ"] += not isinstance(v, jax.core.Tracer)
        return jnp.atleast_1d(v @ (B @ v) - 1.0)

    x, info = eigen_solve(F, REQ, 0, np.zeros(6), "t")
    assert eager == {"F": 0, "REQ": 0}
    import scipy.linalg
    want = scipy.linalg.eigh(np.asarray(A), np.asarray(B), eigvals_only=True)
    assert info["converged"]
    assert np.allclose(info["spectrum"], 0.5 * want, atol=1e-10)
