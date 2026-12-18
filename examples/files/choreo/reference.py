"""Independent checks for the choreography, each measured without sel.

The solved curve claims that n equal bodies, placed one n-th of a period
apart on it, obey Newton's gravity. The referee integrates Newton's
equations (RK4, no sel anywhere) from the solved initial state and
measures how far the integrated bodies drift from the curve; it also
re-computes the action by trapezoid from plain samples, and classifies
the shape (the figure-eight passes through its own origin crossing, the
circle never does).
"""
import numpy as np


def curve(A, B, ts):
    """The solved curve and its first two derivatives at times ts."""
    K = len(A)
    k = np.arange(1, K + 1)[:, None]
    co, si = np.cos(k * ts), np.sin(k * ts)
    x = A @ co
    y = B @ si
    dx = -(A * k[:, 0]) @ si
    dy = (B * k[:, 0]) @ co
    return x, y, dx, dy


def bodies_at(A, B, t, n):
    """Positions and velocities of the n bodies at time t."""
    ts = t + 2 * np.pi * np.arange(n) / n
    x, y, dx, dy = curve(A, B, ts)
    return np.stack([x, y], axis=1), np.stack([dx, dy], axis=1)


def accel(q):
    """Newtonian accelerations, unit masses and G."""
    n = len(q)
    a = np.zeros_like(q)
    for i in range(n):
        d = q - q[i]
        r3 = (d[:, 0] ** 2 + d[:, 1] ** 2) ** 1.5
        r3[i] = np.inf
        a[i] = (d / r3[:, None]).sum(axis=0)
    return a


def integrate(q0, v0, T, steps):
    """RK4 for one period; returns the body-0 track at every step."""
    dt = T / steps
    q, v = q0.copy(), v0.copy()
    track = [q[0].copy()]
    for _ in range(steps):
        k1q, k1v = v, accel(q)
        k2q, k2v = v + 0.5 * dt * k1v, accel(q + 0.5 * dt * k1q)
        k3q, k3v = v + 0.5 * dt * k2v, accel(q + 0.5 * dt * k2q)
        k4q, k4v = v + dt * k3v, accel(q + dt * k3q)
        q = q + dt * (k1q + 2 * k2q + 2 * k3q + k4q) / 6
        v = v + dt * (k1v + 2 * k2v + 2 * k3v + k4v) / 6
        track.append(q[0].copy())
    return np.array(track)


def newton_deviation(A, B, n, steps=20000):
    """Integrate Newton from the solved state for one period; the max
    distance of body 0 from the solved curve, relative to its size."""
    q0, v0 = bodies_at(A, B, 0.0, n)
    track = integrate(q0, v0, 2 * np.pi, steps)
    ts = np.linspace(0, 2 * np.pi, steps + 1)
    x, y, _, _ = curve(A, B, ts)
    err = np.hypot(track[:, 0] - x, track[:, 1] - y)
    return float(err.max() / np.hypot(x, y).max())


def action(A, B, n, M=4096, soft=0.0):
    """The action, re-computed by trapezoid from plain samples: mean
    speed-squared and mean inverse pair separations, n/2 weights --
    the same functional the program states, measured independently."""
    ts = np.linspace(0, 2 * np.pi, M, endpoint=False)
    x, y, dx, dy = curve(A, B, ts)
    kinetic = (n / 2) * np.mean(dx**2 + dy**2)
    potential = 0.0
    for d in range(1, n):
        xs, ys, _, _ = curve(A, B, ts + 2 * np.pi * d / n)
        gap = (x - xs) ** 2 + (y - ys) ** 2 + soft
        potential += np.mean(gap ** (-0.5))
    return float(kinetic + (n / 2) * potential)


def shape(A, B, M=4096):
    """(r_min, r_max) of the curve: the figure-eight crosses its origin
    (r_min near zero), the circle keeps r constant."""
    ts = np.linspace(0, 2 * np.pi, M)
    x, y, _, _ = curve(A, B, ts)
    r = np.hypot(x, y)
    return float(r.min()), float(r.max())
