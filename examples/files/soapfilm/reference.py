"""The independent reference for the soap-film example: the *discrete* area
on an n x n grid, minimised by scipy's L-BFGS-B.

No SEL; JAX appears only as autodiff of the ten-line discrete area, so the
discretisation, objective and solver are all different from the program's.
run.py checks the flagship solve against it and tests/test_soapfilm.py a
smaller grid against the same code.
"""
import numpy as np


def boundary(X, Y):
    """The wavy wire the film hangs from."""
    return 0.4 * np.sin(2 * np.pi * X) * (1 - Y)


def fd_minimal_surface(g, n):
    """Minimise the finite-difference area over the interior heights, the
    boundary g held fixed. Returns (U, area)."""
    import jax
    import jax.numpy as jnp
    import scipy.optimize as so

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
    U = g.copy()
    U[1:-1, 1:-1] = res.x.reshape(n - 1, n - 1)
    return U, float(res.fun)


def pringle_boundary(X, Y, a=0.45):
    """The four-edge sculpted wire of pringle.sel."""
    import numpy as np
    return a * (np.sin(np.pi * X) * (1 - 2 * Y) ** 2
                - np.sin(np.pi * Y) * (1 - 2 * X) ** 2)
