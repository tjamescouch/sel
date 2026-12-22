"""Newton solves for its step exactly up to NEWTON_STEP_DENSE_MAX unknowns.
Above the old limit of 400 it used conjugate gradients, which stalled on a
468-unknown convection problem (convection report, 21 Dec 2026, issue 6.3)."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                   # noqa: E402

from sel.solvers import methods                           # noqa: E402


def badly_scaled(n):
    c = jnp.asarray(np.logspace(0, 4, n))
    return lambda x: jnp.sum(jnp.cosh(c * x - 1.0)) + 0.5 * jnp.sum((x[1:] - x[:-1]) ** 2)


def no_cg(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("conjugate gradients was called")
    monkeypatch.setattr(jax.scipy.sparse.linalg, "cg", refuse)


def test_between_the_old_limit_and_the_new_the_step_is_exact(monkeypatch):
    no_cg(monkeypatch)
    n = 450
    assert methods.NEWTON_DENSE_MAX < n <= methods.NEWTON_STEP_DENSE_MAX
    x, info = methods.newton(badly_scaled(n), np.zeros(n), 60)
    assert info["converged"]
    assert float(jnp.linalg.norm(jax.grad(badly_scaled(n))(x))) < 1e-6


def test_newton_is_still_the_default_only_up_to_the_old_limit():
    assert methods.NEWTON_DENSE_MAX == 400 and methods.NEWTON_STEP_DENSE_MAX == 2048
