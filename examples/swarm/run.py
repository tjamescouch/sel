"""Solve the swarm crossing -- 24 agents, 15,732 pairwise separation
constraints -- check a small instance of the same program against scipy's
SLSQP, and (if matplotlib is installed) draw the vortex the separation
constraint makes.

    python examples/swarm/run.py            # about 20 s; writes swarm.png
"""
import pathlib
import time

import numpy as np

import sel

here = pathlib.Path(__file__).parent


def instance(n, steps, rot, frac):
    """Ring to rotated ring: positions, straight-line start, dmin."""
    dmin = frac * 2 * np.sin(np.pi / n)       # frac of the spacing on the ring
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P0 = np.stack([np.cos(ang), np.sin(ang)], 1)
    P1 = np.stack([np.cos(ang + rot), np.sin(ang + rot)], 1)
    ts = np.linspace(0, 1, steps + 1)
    line = (1 - ts)[:, None, None] * P0[None] + ts[:, None, None] * P1[None]
    data = dict(P0=P0, P1=P1, dmin2=dmin ** 2 * (1 - np.eye(n)),
                T1=steps + 1, T=steps, N=n, lam=2.0)
    return data, line, dmin, ang, ts


def pairwise_min(path):
    n = path.shape[1]
    D = np.sqrt(((path[:, :, None, :] - path[:, None, :, :]) ** 2).sum(-1))
    return (D + np.eye(n) * 9).min(axis=(1, 2))


src = (here / "swarm.sel").read_text()

# --- the flagship instance: 24 agents, 57 time steps, rotation 0.98 pi
N, T = 24, 56
data, line, DMIN, ang, ts = instance(N, T, 0.98 * np.pi, 0.9)
p = sel.Program(src, data=data)
t0 = time.time()
w = p.run("traj", start={"p": line})
print(w)
path = np.asarray(w["p"])
npairs = (T + 1) * N * (N - 1) // 2
print(f"[{time.time() - t0:.1f} s: {(T + 1) * N * 2} unknowns, "
      f"{npairs:,} pairwise constraints "
      f"(handed to the solver as {(T + 1) * N * N:,} rows) "
      f"+ {2 * N * 2} endpoint equalities]")

dmins = pairwise_min(path)
print(f"closest pair ever: {dmins.min():.9f} (dmin {DMIN:.9f}); "
      f"straight lines would reach {pairwise_min(line).min():.3f}")
# the solver may stop with the gradient small, or stalled with the
# constraints met (seen on slow machines) -- so assert on the evidence,
# not on the stop reason
assert w.violation < 1e-6
assert w.converged or w.grad_norm < 1e-4 * (1 + abs(w.objective))
assert dmins.min() > DMIN - 1e-6
assert np.abs(path[0] - data["P0"]).max() < 1e-8
assert np.abs(path[-1] - data["P1"]).max() < 1e-8

# --- independent check: scipy SLSQP on a small instance of the same program
n, steps = 8, 24
sdata, sline, sdmin, _, _ = instance(n, steps, 0.75 * np.pi, 0.46)
ps = sel.Program(src, data=sdata)
ws = ps.run("traj", start={"p": sline})
P0s, P1s = sdata["P0"], sdata["P1"]

import scipy.optimize as so

iu, ju = np.triu_indices(n, 1)


def unpack(z):
    return np.vstack([P0s[None], z.reshape(steps - 1, n, 2), P1s[None]])


def obj(z):
    q = unpack(z)
    return (((q[1:] - q[:-1]) ** 2).sum()
            + 2.0 * ((q[2:] - 2 * q[1:-1] + q[:-2]) ** 2).sum()) / n


def cons(z):
    q = unpack(z)
    return (((q[:, iu, :] - q[:, ju, :]) ** 2).sum(-1) - sdmin ** 2).ravel()


res = so.minimize(obj, sline[1:-1].ravel(), method="SLSQP",
                  constraints=[{"type": "ineq", "fun": cons}],
                  options={"maxiter": 1000, "ftol": 1e-12})
print(f"small instance: SEL {ws.objective:.9f}, SLSQP {res.fun:.9f} "
      f"(success={res.success})")
assert res.success
assert abs(ws.objective - res.fun) < 1e-6 * (1 + res.fun)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from scipy.interpolate import CubicSpline
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

tf = np.linspace(0, 1, 400)
dense = CubicSpline(ts, path, axis=0)(tf)
cmap = plt.get_cmap("twilight")
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.6, 6.2), dpi=160,
                              gridspec_kw={"width_ratios": [1.1, 1]})
for i in range(N):
    pts = dense[:, i, :].reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    col = np.tile(np.array(cmap(ang[i] / (2 * np.pi))), (len(segs), 1))
    col[:, 3] = 0.22 + 0.78 * tf[:-1]          # fade in along the flight
    ax.add_collection(LineCollection(segs, colors=col, lw=1.9, capstyle="round"))
ax.scatter(*data["P1"].T, s=26, c=cmap(ang / (2 * np.pi)), zorder=5)
ax.set_xlim(-1.16, 1.16), ax.set_ylim(-1.16, 1.16)
ax.set_aspect("equal"), ax.set_axis_off()
ax.set_title("24 agents, ring to rotated ring; trails fade in with time",
             fontsize=10, color="0.35")

ax2.plot(ts, pairwise_min(line), color="0.75", lw=1.4,
         label="straight lines (infeasible)")
ax2.plot(ts, dmins, color="#2a6f97", lw=2, label="solved swarm")
ax2.axhline(DMIN, color="0.4", ls="--", lw=1)
ax2.text(0.012, DMIN + 0.004, "dmin", fontsize=9, color="0.4")
ax2.set_xlabel("t"), ax2.set_ylabel("closest pair distance")
ax2.legend(frameon=False, fontsize=9, loc="center")
ax2.spines[["top", "right"]].set_visible(False)
ax2.set_title("the constraint, exactly active through the crossing",
              fontsize=10, color="0.35")
fig.suptitle("the swarm crossing: argmin energy  st  apart at every moment "
             f"-- {npairs:,} pairwise constraints", y=0.98)
fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.1, wspace=0.12)
fig.savefig(here / "swarm.png")
print(f"wrote {here / 'swarm.png'}")
