"""Solve the damped pendulum from several initial angles, check each
trajectory against an RK45 integration, and (if matplotlib is installed)
draw the phase portrait.

    python examples/files/pendulum/run.py          # about 30 s; writes pendulum.png
"""
import pathlib

import numpy as np
from scipy.integrate import solve_ivp

import sel

here = pathlib.Path(__file__).parent
SRC = (here / "pendulum.sel").read_text()
C, T = 0.25, 20.0
STARTS = [0.8, 1.6, 2.4, 3.0]

ts = np.linspace(0, T, 600)
solutions = []
for th0 in STARTS:
    p = sel.Program(SRC).edit(th0=f"th0 = {th0}")
    w = p.run("swing")
    u = w["th"]                                  # the solved motion, callable
    ref = solve_ivp(lambda t, y: [y[1], -C * y[1] - np.sin(y[0])],
                    (0, T), [th0, 0.0], t_eval=ts[::24], rtol=1e-10, atol=1e-10)
    err = float(np.max(np.abs(np.array([float(u(t)) for t in ref.t]) - ref.y[0])))
    print(f"th0 = {th0}: objective {w.objective:.2e}, max |SEL - RK45| = {err:.2e}")
    solutions.append((th0, u, ref))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

fig, ax = plt.subplots(figsize=(9, 6.5), dpi=160)
th_g, v_g = np.meshgrid(np.linspace(-3.6, 3.6, 41), np.linspace(-2.9, 2.9, 31))
ax.streamplot(th_g, v_g, v_g, -C * v_g - np.sin(th_g),
              color="0.82", density=1.3, linewidth=0.7, arrowsize=0.8)
colors = plt.cm.viridis(np.linspace(0.15, 0.85, len(STARTS)))
for (th0, u, ref), col in zip(solutions, colors):
    th = np.array([float(u(t)) for t in ts])
    v = np.array([float(u.derivative(t)) for t in ts])
    ax.plot(th, v, color=col, lw=2.2, label=f"$\\theta_0$ = {th0}", zorder=3)
    ax.plot([th0], [0.0], "o", color=col, ms=7, zorder=4)
    ax.plot(ref.y[0], ref.y[1], ".", color="black", ms=2.6, zorder=5)
for eq, marker in ((0.0, "o"), (np.pi, "x"), (-np.pi, "x")):
    ax.plot([eq], [0.0], marker, color="0.25", ms=8, mew=2, zorder=4)
ax.set_xlabel(r"$\theta$  (angle)")
ax.set_ylabel(r"$\dot\theta$  (angular velocity)")
ax.set_title("Damped pendulum  $\\ddot\\theta + 0.25\\,\\dot\\theta + \\sin\\theta = 0$\n"
             "SEL: argmin over $\\theta(t)$ of the squared ODE residual; dots: RK45")
ax.legend(loc="upper right", framealpha=0.9)
ax.set_xlim(-3.6, 3.6)
ax.set_ylim(-2.9, 2.9)
fig.tight_layout()
fig.savefig(here / "pendulum.png")
print(f"wrote {here / 'pendulum.png'}")
