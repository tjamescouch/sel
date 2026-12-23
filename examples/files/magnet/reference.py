"""The magnetic pendulum without SEL, two ways.

`euler` is the program's own scheme (semi-implicit Euler) in a numpy loop: the
same arithmetic, so it should give the same snapshots. `settle` is a different
method: scipy's adaptive Runge-Kutta (DOP853) on the same equations of motion,
to a tight tolerance. It says where the true pendulum ends, which the fixed
step can only approximate."""
import numpy as np
from scipy.integrate import solve_ivp

MAGNETS = np.array([[1.0, 0.0], [-0.5, 0.8660254], [-0.5, -0.8660254]])
K, B, H2 = 0.5, 0.18, 0.09


def accel(x, y, vx, vy):
    ax = -K * x - B * vx
    ay = -K * y - B * vy
    for mx, my in MAGNETS:
        d3 = ((mx - x) ** 2 + (my - y) ** 2 + H2) ** 1.5
        ax = ax + (mx - x) / d3
        ay = ay + (my - y) / d3
    return ax, ay


def grid(n, half, rows=None):
    """The starting points of rows `rows` of the n by n picture."""
    rows = np.arange(n) if rows is None else np.asarray(rows)
    x = -half + 2 * half * np.arange(n) / (n - 1)
    y = half - 2 * half * rows / (n - 1)
    return np.broadcast_to(x, (len(rows), n)).copy(), np.broadcast_to(y[:, None], (len(rows), n)).copy()


def euler(x, y, steps, dt, every):
    """Snapshots of the position every `every` steps: [steps // every, ...]."""
    x, y = np.array(x, float), np.array(y, float)
    vx, vy = np.zeros_like(x), np.zeros_like(y)
    sx, sy = [], []
    for t in range(1, steps + 1):
        ax, ay = accel(x, y, vx, vy)
        vx, vy = vx + dt * ax, vy + dt * ay
        x, y = x + dt * vx, y + dt * vy
        if t % every == 0:
            sx.append(x.copy())
            sy.append(y.copy())
    return np.array(sx), np.array(sy)


def settle(x0, y0, t_end):
    """Where the pendulum released at rest from (x0, y0) is at t_end."""
    def rhs(t, s):
        ax, ay = accel(s[0], s[1], s[2], s[3])
        return [s[2], s[3], ax, ay]
    r = solve_ivp(rhs, (0.0, t_end), [x0, y0, 0.0, 0.0], method="DOP853", rtol=1e-11, atol=1e-12)
    return r.y[0, -1], r.y[1, -1]


def home(x, y):
    """Which magnet each point is nearest, and how far it is from it."""
    d = np.stack([(x - mx) ** 2 + (y - my) ** 2 for mx, my in MAGNETS])
    return d.argmin(0), np.sqrt(d.min(0))
