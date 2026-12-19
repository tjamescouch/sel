"""Independent answers for the heavy soap film. No SEL.

Two kinds. Between two parallel walls the film is a catenary in closed
form, with a load past which none exists. On the square frame the film is a
mesh of flat triangles, whose area and weight are exact, and Newton finds
its equilibrium. There the centre sag is prescribed and the load solved for,
because the load is not monotone in the sag: its maximum is the limit.
"""
import functools

import numpy as np
import scipy.optimize as so


# ------------------------------------------------- between walls: closed form
# w = 1 + k u turns the energy into (1/k) int w sqrt(k^2 + w'^2) dx, the
# catenoid's area: w = c cosh(k (x - 1/2) / c), with c cosh(k / 2c) = 1.

def strip_limit():
    """The largest load a film between walls one apart can carry."""
    r = so.minimize_scalar(lambda c: -2 * c * np.arccosh(1 / c),
                           bounds=(0.1, 0.99), method="bounded",
                           options={"xatol": 1e-12})
    return -r.fun, r.x


def strip_c(k):
    """Minimum of w on the stable (shallow) branch."""
    _, at = strip_limit()
    return so.brentq(lambda c: 2 * c * np.arccosh(1 / c) - k, at, 1 - 1e-14,
                     xtol=1e-15)


def strip(x, k):
    c = strip_c(k)
    return (c * np.cosh(k * (x - 0.5) / c) - 1) / k


def strip_energy(k):
    """Energy per unit length of wall."""
    c = strip_c(k)
    return c / 2 + c * c / (2 * k) * np.sinh(k / c)


# ------------------------------------------------ on a square: flat triangles

def mesh_energy(U, k):
    """Area plus weight of the triangulated film: each cell cut in two."""
    import jax.numpy as jnp

    h = 1.0 / (U.shape[0] - 1)
    a, b, c, d = U[:-1, :-1], U[1:, :-1], U[:-1, 1:], U[1:, 1:]
    lower = (1 + k * (a + b + d) / 3) * jnp.sqrt(1 + ((b - a) ** 2 + (d - b) ** 2) / h ** 2)
    upper = (1 + k * (a + c + d) / 3) * jnp.sqrt(1 + ((d - c) ** 2 + (c - a) ** 2) / h ** 2)
    return h * h / 2 * jnp.sum(lower + upper)


@functools.lru_cache
def _system(n):
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    m = (n - 1) ** 2
    mid = (m - 1) // 2                        # n even: the centre node

    def energy(z, k):
        U = jnp.zeros((n + 1, n + 1)).at[1:-1, 1:-1].set(z.reshape(n - 1, n - 1))
        return mesh_energy(U, k)

    def residual(q, sag):
        return jnp.append(jax.grad(energy)(q[:-1], q[-1]) * n * n, q[mid] + sag)

    return (jax.jit(residual), jax.jit(jax.jacfwd(residual)), jax.jit(energy))


def square_film(sag, n, q=None):
    """The film on an n x n mesh whose centre hangs `sag` below the frame:
    (heights, load, energy, unknowns to start the next one from)."""
    residual, jacobian, energy = _system(n)
    if q is None:
        s = np.sin(np.pi * np.arange(1, n) / n)
        first = min(sag, 0.04)
        q = np.append(-first * np.outer(s, s).ravel(), first / 0.0737)
        for shallower in np.arange(0.04, sag, 0.04):
            q = square_film(shallower, n, q)[3]
    for _ in range(40):
        step = np.linalg.solve(jacobian(q, sag), residual(q, sag))
        q = q - step
        if np.max(np.abs(step)) < 1e-9:       # Newton: the next is ~1e-18
            U = np.zeros((n + 1, n + 1))
            U[1:-1, 1:-1] = q[:-1].reshape(n - 1, n - 1)
            return U, float(q[-1]), float(energy(q[:-1], q[-1])), q
    raise ArithmeticError(f"no film with sag {sag} on a {n} x {n} mesh")


def softest(U, k):
    """The smallest eigenvalue of the energy's Hessian on the mesh: positive
    where the film hangs at a minimum, negative where it only balances."""
    import jax

    n = U.shape[0] - 1
    H = jax.hessian(_system(n)[2])(U[1:-1, 1:-1].ravel(), k)
    return float(np.linalg.eigvalsh(np.asarray(H))[0])


def square_load_curve(sags, n):
    q, loads = None, []
    for s in sags:
        _, k, _, q = square_film(s, n, q)
        loads.append(k)
    return np.array(loads)


def square_limit(n):
    """(largest load, its sag) on an n x n mesh."""
    q, best, start = None, 0.0, None
    for s in np.arange(0.04, 0.321, 0.04):
        q = square_film(s, n, q)[3]
        if q[-1] > best:
            best, start = q[-1], q
    r = so.minimize_scalar(lambda s: -square_film(s, n, start)[1],
                           bounds=(0.1, 0.32), method="bounded",
                           options={"xatol": 1e-6})
    return -r.fun, r.x
