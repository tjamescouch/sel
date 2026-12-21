"""The decision vector is split into its unknowns inside the compiled
objective. How it is split decides what the gradient costs: the gradient of
a split is one concatenate, but the gradient of k slices is k vectors padded
to full length and added, which on the stories transformer (36 unknowns,
3.2M weights) was 6% of every training step."""
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp                                  # noqa: E402

from sel.solvers.problem import flatten                  # noqa: E402


def _pieces():
    rng = np.random.default_rng(0)
    return [rng.standard_normal(sh) for sh in [(3, 4), (5,), (), (2, 2, 2), (7, 1)]]


def test_split_and_back_is_the_identity():
    values = _pieces()
    x0, unravel = flatten(values)
    assert x0.shape == (sum(v.size for v in values),)
    for got, want in zip(unravel(x0), values):                       # concrete: on the host
        assert got.shape == want.shape and np.allclose(got, want, rtol=1e-6)
    traced = jax.jit(lambda x: unravel(x))(x0)                         # traced: with jnp
    for got, want in zip(traced, values):
        assert got.shape == want.shape and np.allclose(got, want, rtol=1e-6)


def test_gradient_through_the_split_pads_nothing():
    values = _pieces()
    x0, unravel = flatten(values)
    f = lambda x: sum(jnp.sum(jnp.sin(p) * (i + 1)) for i, p in enumerate(unravel(x)))
    text = str(jax.make_jaxpr(jax.grad(f))(x0))
    assert " pad[" not in text and "pad(" not in text, "a slice per unknown: its gradient pads each to full length"
    assert text.count("concatenate") == 1
    want = np.concatenate([np.ravel(np.cos(v) * (i + 1)) for i, v in enumerate(values)])
    assert np.allclose(jax.grad(f)(x0), want, rtol=1e-5, atol=1e-6)
