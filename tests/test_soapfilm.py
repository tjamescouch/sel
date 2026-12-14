"""The soap-film example: the SEL solution of the minimal-surface problem
agrees with an independent finite-difference minimisation."""
import pathlib

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp  # noqa: E402
import scipy.optimize as so  # noqa: E402

import sel  # noqa: E402

EX = pathlib.Path(__file__).parent.parent / "examples" / "soapfilm"


def test_soapfilm_matches_finite_differences():
    p = sel.load(EX / "soapfilm.sel")
    w = p.run("area")
    assert w.converged
    v = w["v"]

    n = 32
    xs = np.linspace(0, 1, n + 1)
    X, Y = np.meshgrid(xs, xs, indexing="ij")
    g = 0.4 * np.sin(2 * np.pi * X) * (1 - Y)
    U = g + X * (1 - X) * Y * (1 - Y) * np.array([[float(v(x, y)) for y in xs] for x in xs])

    h = 1.0 / n

    def discrete_area(z):
        Z = jnp.asarray(g).at[1:-1, 1:-1].set(z.reshape(n - 1, n - 1))
        ux = (Z[1:, :-1] - Z[:-1, :-1] + Z[1:, 1:] - Z[:-1, 1:]) / (2 * h)
        uy = (Z[:-1, 1:] - Z[:-1, :-1] + Z[1:, 1:] - Z[1:, :-1]) / (2 * h)
        return jnp.sum(jnp.sqrt(1 + ux ** 2 + uy ** 2)) * h * h

    vg = jax.jit(jax.value_and_grad(discrete_area))
    res = so.minimize(lambda z: [np.asarray(r, dtype=np.float64) for r in vg(jnp.asarray(z))],
                      np.zeros((n - 1) * (n - 1)), jac=True, method="L-BFGS-B",
                      options={"maxiter": 20000, "ftol": 1e-16, "gtol": 1e-12})
    U_fd = g.copy()
    U_fd[1:-1, 1:-1] = res.x.reshape(n - 1, n - 1)

    assert abs(w.objective - res.fun) < 2e-3          # two discretisations of one area
    assert np.max(np.abs(U - U_fd)) < 2e-2            # worst case sits at the wavy edge
    # the boundary is exact by construction
    np.testing.assert_allclose(U[:, 0], g[:, 0], atol=1e-12)
    np.testing.assert_allclose(U[0, :], 0.0, atol=1e-12)
