"""Run Gray-Scott reaction-diffusion in three parameter regimes, check the
scan step-for-step against a plain numpy loop, recover the feed and kill
rates by differentiating through the rollout, and (if matplotlib is
installed) draw the patterns forming.

    python examples/turing/run.py           # about a minute; writes turing.png
"""
import pathlib
import time

import numpy as np

import sel

here = pathlib.Path(__file__).parent

N, T = 128, 3500
DT, DU, DV = 1.0, 0.16, 0.08
T0, W = 2000, 25
REGIMES = [("mitosis", 0.0367, 0.0649),
           ("coral", 0.0545, 0.0620),
           ("solitons", 0.0300, 0.0620)]

# the periodic second-difference matrix: (A X + X A) is the 5-point Laplacian
A = (np.diag(-2.0 * np.ones(N)) + np.diag(np.ones(N - 1), 1)
     + np.diag(np.ones(N - 1), -1))
A[0, -1] = A[-1, 0] = 1.0

# a few seeded squares plus noise, the standard Gray-Scott start
rng = np.random.default_rng(0)
U0 = np.ones((N, N))
V0 = np.zeros((N, N))
for (i, j) in [(N // 2, N // 2), (20, 30), (100, 90), (30, 100), (95, 25)]:
    U0[i - 4:i + 4, j - 4:j + 4] = 0.50
    V0[i - 4:i + 4, j - 4:j + 4] = 0.25
U0 += 0.02 * rng.standard_normal((N, N))
V0 += 0.02 * np.abs(rng.standard_normal((N, N)))

src = (here / "turing.sel").read_text()


def program(f, k):
    return sel.Program(src, data=dict(A=A, U0=U0, V0=V0, dt=DT, Du=DU, Dv=DV,
                                      f=f, k=k, T=T, T0=T0, W=W,
                                      th0=np.array([0.05, 0.05])))


# --- the three regimes, keeping four snapshots of V from each scan
frames, times = {}, [500, 1500, 2500, T]
p = None
for name, f, k in REGIMES:
    q = program(f, k)
    t0 = time.time()
    frames[name] = [np.asarray(q.eval(f"V[{t}]")) for t in times]
    dt_run = time.time() - t0
    rate = T * 2 * N * N / dt_run / 1e6
    print(f"{name:<9} f={f} k={k}: {T} steps of two {N}x{N} fields "
          f"in {dt_run:.1f} s ({rate:.0f} Mcell-steps/s)")
    p = q if name == "mitosis" else p   # keep mitosis for the checks below
    del q

# --- check: the scan equals a plain numpy loop, step for step
f, k = REGIMES[0][1], REGIMES[0][2]
U, V = U0.copy(), V0.copy()
for t in range(400):
    lu, lv = A @ U + U @ A, A @ V + V @ A
    U, V = (U + DT * (DU * lu - U * V ** 2 + f * (1 - U)),
            V + DT * (DV * lv + U * V ** 2 - (f + k) * V))
err = max(np.abs(np.asarray(p.eval("U[400]")) - U).max(),
          np.abs(np.asarray(p.eval("V[400]")) - V).max())
print(f"scan vs numpy loop after 400 steps: max |diff| = {err:.2e}")
assert err < 1e-11

# --- the inverse problem: recover (f, k) from two patterns 25 steps apart
t0 = time.time()
w = p.run("fit")
print(w)
th = np.asarray(w["th"])
print(f"recovered (f, k) = ({th[0]:.10f}, {th[1]:.10f}) "
      f"in {time.time() - t0:.1f} s; true ({f}, {k})")
assert np.abs(th - [f, k]).max() < 1e-7

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

fig, axes = plt.subplots(3, 4, figsize=(11.6, 9.2), dpi=160)
for row, (name, f, k) in enumerate(REGIMES):
    for col, t in enumerate(times):
        ax = axes[row, col]
        ax.imshow(frames[name][col], cmap="magma", interpolation="bilinear")
        ax.set_axis_off()
        if row == 0:
            ax.set_title(f"t = {t}", fontsize=11, color="0.35")
fig.suptitle("Gray-Scott reaction-diffusion: two coupled recurrences, "
             "one scan of 3,500 steps -- three feed/kill rates", y=0.98)
fig.subplots_adjust(left=0.14, right=0.99, top=0.92, bottom=0.01,
                    wspace=0.03, hspace=0.03)
for row, (name, f, k) in enumerate(REGIMES):
    y = axes[row, 0].get_position().y0 + axes[row, 0].get_position().height / 2
    fig.text(0.012, y, f"{name}\nf = {f:g}, k = {k:g}",
             ha="left", va="center", fontsize=10, color="0.3")
fig.savefig(here / "turing.png")
print(f"wrote {here / 'turing.png'}")
