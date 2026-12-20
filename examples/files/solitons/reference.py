"""What the solitons must equal: exact energies and profiles where they
exist, and a separate boundary-value solve for the Skyrmion."""
import numpy as np
from scipy.integrate import solve_bvp

KINK = 2 * np.sqrt(2) / 3
VORTEX = np.pi
MONOPOLE = 4 * np.pi


def kink_profile(x):
    return np.tanh(x / np.sqrt(2))


def monopole_profiles(x):
    """Prasad-Sommerfield: (H, K)."""
    return 1 / np.tanh(x) - 1 / x, x / np.sinh(x)


def skyrmion_energy(R=20.0, eps=1e-3):
    """Solve the hedgehog's Euler-Lagrange equation with scipy and return
    its energy over 12 pi^2, tail included. No SEL code is involved."""
    def rhs(r, y):
        F, G = y
        s, c = np.sin(F), np.cos(F)
        top = -2 * r * G + 2 * s * c + 2 * s**3 * c / r**2 - 2 * s * c * G * G
        return np.vstack([G, top / (r * r + 2 * s * s)])

    def bc(u, v):  # F = pi + F'(0) r at the origin, F ~ 1/r^2 at the end
        return [u[0] - np.pi - eps * u[1], v[1] + 2 * v[0] / R]

    # a finer start or tolerance stalls: rounding near r = 0 hides the residual
    r = np.geomspace(eps, R, 1000)
    guess = np.vstack([np.pi / (1 + r**2), -2 * np.pi * r / (1 + r**2) ** 2])
    sol = solve_bvp(rhs, bc, r, guess, tol=1e-8, max_nodes=200000)
    assert sol.status == 0, sol.message
    x = np.linspace(eps, R, 400001)
    F, G = sol.sol(x)
    s = np.sin(F)
    e = x**2 * G**2 + 2 * s**2 * (1 + G**2) + s**4 / x**2
    inner = e[0] * eps / 3  # the density starts as r^2
    area = np.sum((e[1:] + e[:-1]) / 2) * (x[1] - x[0])
    return (area + inner + 2 * R * F[-1] ** 2) / (3 * np.pi)
