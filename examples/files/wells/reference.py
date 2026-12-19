"""The valleys found without SEL: the surface in numpy, every local minimum of
a fine grid, each polished by scipy."""
import numpy as np
import scipy.optimize as so


def V(x, y):
    return (0.08 * (x ** 2 + y ** 2) + 0.45 * np.sin(2.1 * x) * np.cos(2.1 * y)
            - 1.6 * np.exp(-((x - 1.2) ** 2 + (y - 0.9) ** 2))
            - 1.4 * np.exp(-((x + 1.3) ** 2 + (y - 1.0) ** 2))
            - 1.3 * np.exp(-((x - 0.2) ** 2 + (y + 1.4) ** 2))
            + 0.55 * np.cos(1.7 * np.sqrt(x ** 2 + y ** 2 + 0.2)))


def valleys(half=3.0, n=601):
    """[(x, y, V)] inside the window, deepest first."""
    g = np.linspace(-half, half, n)
    Z = V(*np.meshgrid(g, g, indexing="ij"))
    c = Z[1:-1, 1:-1]
    low = np.ones_like(c, bool)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            if i or j:
                low &= c < Z[1 + i:n - 1 + i, 1 + j:n - 1 + j]
    out = []
    for i, j in zip(*np.nonzero(low)):
        r = so.minimize(lambda p: V(*p), (g[i + 1], g[j + 1]), method="BFGS",
                        options={"gtol": 1e-9})
        out.append((*r.x, r.fun))
    return sorted(out, key=lambda v: v[2])
