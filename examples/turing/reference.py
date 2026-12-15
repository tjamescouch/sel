"""The independent reference for the Turing example: Gray-Scott stepped by a
plain numpy loop, plus the shared problem pieces (the periodic Laplacian
matrix and the seeded start).

Plain numpy, no SEL, no JAX -- run.py checks the flagship scan against it
and tests/test_turing.py checks a small instance against the same code.
"""
import numpy as np


def laplacian_matrix(n):
    """The periodic second-difference matrix: (A X + X A) is the 5-point
    Laplacian of X on the n x n torus."""
    A = (np.diag(-2.0 * np.ones(n)) + np.diag(np.ones(n - 1), 1)
         + np.diag(np.ones(n - 1), -1))
    A[0, -1] = A[-1, 0] = 1.0
    return A


def seeded_start(n, squares, seed):
    """The standard Gray-Scott start: a few seeded squares plus noise."""
    rng = np.random.default_rng(seed)
    U = np.ones((n, n))
    V = np.zeros((n, n))
    for (i, j) in squares:
        U[i - 4:i + 4, j - 4:j + 4] = 0.50
        V[i - 4:i + 4, j - 4:j + 4] = 0.25
    U += 0.02 * rng.standard_normal((n, n))
    V += 0.02 * np.abs(rng.standard_normal((n, n)))
    return U, V


def rollout(U0, V0, A, dt, Du, Dv, f, k, steps):
    """Gray-Scott by explicit Euler, one plain numpy step at a time."""
    U, V = U0.copy(), V0.copy()
    for _ in range(steps):
        lu, lv = A @ U + U @ A, A @ V + V @ A
        U, V = (U + dt * (Du * lu - U * V ** 2 + f * (1 - U)),
                V + dt * (Dv * lv + U * V ** 2 - (f + k) * V))
    return U, V
