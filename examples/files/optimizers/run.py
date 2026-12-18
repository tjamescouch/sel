"""Race three SEL step rules down the Rosenbrock valley, check the rule
machinery against the hand-written recurrence and a numpy loop, and (if
matplotlib is installed) draw the trajectories.

    python examples/files/optimizers/run.py          # a few seconds; writes optimizers.png
"""
import pathlib

import numpy as np

import sel

here = pathlib.Path(__file__).parent
P0 = np.array([-1.5, 1.8])

p = sel.Program((here / "optimizers.sel").read_text())   # p0 is the in-file default
w = p.run("fit")
traj = {name: np.asarray(p.eval(name)) for name in ("xg", "xm", "xs")}

# the rule machinery and the recurrence are the same arithmetic: exact match
gap = np.max(np.abs(np.asarray(w["p"]) - traj["xm"][-1]))
print(f"via rule(mom) vs the mom recurrence: |gap| = {gap:.2e}")
assert gap < 1e-12

# and both match a plain numpy loop
lo = lambda q: (1 - q[0]) ** 2 + 100 * (q[1] - q[0] ** 2) ** 2
grad = lambda q: np.array([-2 * (1 - q[0]) - 400 * q[0] * (q[1] - q[0] ** 2),
                           200 * (q[1] - q[0] ** 2)])
x, m = P0.copy(), np.zeros(2)
for _ in range(500):
    m = 0.95 * m + grad(x)
    x = x - 0.0015 * m
print(f"numpy momentum loop vs SEL: |gap| = {np.max(np.abs(x - traj['xm'][-1])):.2e}")
assert np.max(np.abs(x - traj["xm"][-1])) < 1e-12

for name, label in (("xg", "gradient descent"), ("xm", "momentum"), ("xs", "sign-momentum")):
    q = traj[name][-1]
    print(f"{label:17s} after 500 steps: loss {lo(q):10.3e} at ({q[0]:+.3f}, {q[1]:+.3f})")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

xs_g = np.linspace(-2.0, 2.0, 400)
ys_g = np.linspace(-1.0, 3.0, 400)
X, Y = np.meshgrid(xs_g, ys_g)
Z = np.log10((1 - X) ** 2 + 100 * (Y - X ** 2) ** 2 + 1e-12)

fig, ax = plt.subplots(figsize=(8.6, 6.8), dpi=160)
ax.contourf(X, Y, Z, levels=28, cmap="Greys", alpha=0.55)
ax.contour(X, Y, Z, levels=14, colors="0.55", linewidths=0.4)
styles = {"xg": ("#2a6f97", "gradient descent    gd(x, gr) = x - lr gr"),
          "xm": ("#c1121f", "momentum    mom(x, gr, m) = (x - lr (mu m + gr), mu m + gr)"),
          "xs": ("#e09f3e", "sign-momentum    sgn(x, gr, m) = (x - lr sign(.9 m + gr), ...)")}
for name, (col, label) in styles.items():
    t = traj[name]
    ax.plot(t[:, 0], t[:, 1], color=col, lw=1.9, label=label, zorder=3)
    ax.plot(t[-1, 0], t[-1, 1], "o", color=col, ms=6, zorder=4)
ax.plot(*P0, "o", color="black", ms=7, zorder=5)
ax.annotate("start", P0, textcoords="offset points", xytext=(8, 4), fontsize=9)
ax.plot([1], [1], "*", color="black", ms=15, zorder=5)
ax.annotate("optimum (1, 1)", (1, 1), textcoords="offset points", xytext=(8, -12), fontsize=9)
ax.set_xlim(-2, 2)
ax.set_ylim(-1, 3)
ax.set_xlabel("$p_0$")
ax.set_ylabel("$p_1$")
ax.set_title("Optimizers as programs:  fit via rule(mom) steps 500\n"
             "each path is a SEL step rule; 500 steps on the Rosenbrock valley")
ax.legend(loc="lower right", fontsize=8.2, framealpha=0.92)
fig.tight_layout()
fig.savefig(here / "optimizers.png")
print(f"wrote {here / 'optimizers.png'}")
