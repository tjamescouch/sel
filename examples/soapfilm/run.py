"""Solve the soap film, check it against an independent finite-difference
minimisation of the same area, and (if matplotlib is installed) draw it.

    python examples/soapfilm/run.py          # about 10 s
"""
import pathlib
import time

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so

import sel

here = pathlib.Path(__file__).parent

t0 = time.time()
p = sel.load(here / "soapfilm.sel")
w = p.run("area")
v = w["v"]
print(w)
print(f"[solved in {time.time() - t0:.1f} s]")

# sample the film on a grid
n = 48
xs = np.linspace(0, 1, n + 1)
X, Y = np.meshgrid(xs, xs, indexing="ij")
g = 0.4 * np.sin(2 * np.pi * X) * (1 - Y)
U = g + X * (1 - X) * Y * (1 - Y) * np.array([[float(v(x, y)) for y in xs] for x in xs])

# an independent check: minimise the *discrete* area on the same grid
h = 1.0 / n


def discrete_area(z):
    Z = jnp.asarray(g).at[1:-1, 1:-1].set(z.reshape(n - 1, n - 1))
    ux = (Z[1:, :-1] - Z[:-1, :-1] + Z[1:, 1:] - Z[:-1, 1:]) / (2 * h)
    uy = (Z[:-1, 1:] - Z[:-1, :-1] + Z[1:, 1:] - Z[1:, :-1]) / (2 * h)
    return jnp.sum(jnp.sqrt(1 + ux ** 2 + uy ** 2)) * h * h


vg = jax.jit(jax.value_and_grad(discrete_area))
res = so.minimize(lambda z: [np.asarray(r, dtype=np.float64) for r in vg(jnp.asarray(z))],
                  np.zeros((n - 1) * (n - 1)), jac=True, method="L-BFGS-B",
                  options={"maxiter": 20000, "ftol": 1e-16, "gtol": 1e-12})
U_fd = g.copy()
U_fd[1:-1, 1:-1] = res.x.reshape(n - 1, n - 1)
print(f"area: SEL {w.objective:.6f}, finite differences {res.fun:.6f} "
      f"(each carries its own discretisation error)")
print(f"max pointwise gap between the two solutions: {np.max(np.abs(U - U_fd)):.1e}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")
fig = plt.figure(figsize=(7.5, 5.6), dpi=160)
ax = fig.add_subplot(projection="3d")
ax.plot_surface(X, Y, U, cmap="viridis", rstride=1, cstride=1, linewidth=0, antialiased=True)
ax.set_title("The soap film: argmin over v of the area functional")
ax.set_xlabel("x"), ax.set_ylabel("y")
ax.view_init(elev=28, azim=-60)
fig.tight_layout()
fig.savefig(here / "soapfilm.png")
print(f"wrote {here / 'soapfilm.png'}")
