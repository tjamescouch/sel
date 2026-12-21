"""Run two shear layers through roll-up, pairing and merging, check the
energy balance, compare the whole flow with an independent FFT solver
(reference.py), recover the viscosity from two snapshots by differentiating
through 50 steps, measure the time-step error, and draw five moments.

    python examples/files/flow/run.py          # a few minutes, about 5 GB; writes flow.png
    python examples/files/flow/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np
from scipy.integrate import simpson

import reference
import sel

here = pathlib.Path(__file__).parent
MOMENTS = [(0, "t = 0"), (400, "t = 4: roll-up"), (800, "t = 8: pairing"),
           (1200, "t = 12: merging"), (4000, "t = 40: one of each left")]


def gap(a, b):
    return np.abs(a - b).max() / np.abs(b).max()


def say(name, value, limit):
    print(f"{name:<46} {value:9.2e}   (limit {limit:g})", flush=True)
    assert value < limit, name


# ---------------------------------------------------------------- solve

def solve(p=None):
    """The program and the Fourier coefficients of every step."""
    p = p or sel.load(here / "flow.sel")
    t0 = time.time()
    W = np.asarray(p.eval("W"))
    print(f"{len(W) - 1} steps, coefficients {W.shape[1:]}: {time.time() - t0:.0f} s")
    assert np.isfinite(W).all()
    return p, W


# ---------------------------------------------------------------- check

def check(p, W, compare=(500, 1000, 2000), resolved=1e-3):
    E = lambda e: np.asarray(p.eval(e))
    nu, dt, m = float(E("nu")), float(E("dt")), int(E("m"))

    # the basis is orthonormal, and the highest modes are nearly empty
    Q = E("Q")
    say("basis: |Q'Q - I|", np.abs(Q.T @ Q - np.eye(2 * m + 1)).max(), 1e-12)
    if resolved:
        c = np.abs(W[-1])
        say("resolution: |mode m-5..m| / largest", c[m - 5:m + 1].max() / c.max(), resolved)

    # dE/dt = -2 nu Z
    en, z = E("energy"), E("enstrophy")
    lost = en[0] - en[-1]
    say("energy lost against 2 nu int Z dt",
        abs(lost - 2 * nu * simpson(z, dx=dt)) / lost, 1e-5)

    # an independent solver, at the same time step
    w0 = E("w0")
    for s in compare:
        say(f"against FFT at t = {s * dt:g}",
            gap(Q @ W[s] @ Q.T, reference.run(w0, nu, dt, s, m)), 1e-3)

    # the inverse problem: the viscosity, from the flow at two steps
    t0 = time.time()
    w = p.run("fit")
    print(w)
    assert w.converged
    say(f"viscosity from two snapshots ({time.time() - t0:.0f} s)",
        abs(float(w["z"]) / nu - 1), 1e-8)


def time_step(p, steps=500, limits=((1, 5e-3), (2, 3e-4), (4, 3e-5))):
    """The flow after `steps` steps, at dt, dt/2 and dt/4, against the FFT
    solver at dt/8: a fourth-order method loses 16 times the error each time."""
    E = lambda e: np.asarray(p.eval(e))
    nu, dt, m = float(E("nu")), float(E("dt")), int(E("m"))
    fine = reference.run(E("w0"), nu, dt / 8, 8 * steps, m)
    errs = []
    for k, limit in limits:
        q = p.edit(dt=f"dt = {dt / k}", T=f"T = {steps * k}")
        errs.append(gap(np.asarray(q.eval(f"vort({steps * k})")), fine))
        say(f"time step: dt / {k} at t = {steps * dt:g}", errs[-1], limit)
    return errs


# ----------------------------------------------------------------- draw

def draw(p, W):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    Q = np.asarray(p.eval("Q"))
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.5), dpi=160)
    for ax, (t, title) in zip(axes, MOMENTS):
        ax.imshow(Q @ W[t] @ Q.T, origin="lower", cmap="berlin", vmin=-7, vmax=7,
                  interpolation="bilinear")
        ax.set_axis_off()
        ax.set_title(title, fontsize=11, color="0.7")
    fig.suptitle("2D Navier-Stokes: two shear layers roll up, pair and merge "
                 "-- vorticity, 4,000 steps as one scan", y=0.98)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.82, bottom=0.01, wspace=0.02)
    fig.savefig(here / "flow.png")
    print(f"wrote {here / 'flow.png'}")


if __name__ == "__main__":
    p, W = solve()
    check(p, W)
    if "--no-plot" not in sys.argv:
        draw(p, W)
    del W
    time_step(p)
    print("all checks pass")
