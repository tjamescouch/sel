"""The KAN example: train in sel, then check in numpy (reference.py)
that the net generalises and that each learned edge is the readable
part it should be.

    python examples/files/kan/run.py
"""
import pathlib

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent


def solve():
    p = sel.load(here / "kan.sel")
    w = p.run("kan")
    print(w)
    assert w.converged
    assert float(w.objective) < 1e-4
    return np.asarray(w["A"]), np.asarray(w["B"])


def check(A, B):
    # the training data was never seen by this forward pass: numpy end
    # to end, fresh points
    X = reference.samples(400, offset=10_000)
    err = np.mean((reference.forward(A, B, X) - reference.target(X)) ** 2)
    print(f"held-out mse (sel-free forward): {err:.2e}")
    assert err < 1e-3

    # the inner edges are the parts of the formula, up to affine scale
    s = np.linspace(-1, 1, 401)
    r2_sin, fit_sin = reference.affine_r2(reference.edge(A[0, 0], s), np.sin(np.pi * s))
    r2_sq, fit_sq = reference.affine_r2(reference.edge(A[0, 1], s), s ** 2)
    print(f"edge 0 ~ sin(pi x): R^2 {r2_sin:.4f};  edge 1 ~ y^2: R^2 {r2_sq:.4f}")
    assert r2_sin > 0.99 and r2_sq > 0.99

    # the outer edge is an exponential: log of it is affine in its input
    inner = reference.edge(A[0, 0], reference.samples(600)[:, 0]) \
        + reference.edge(A[0, 1], reference.samples(600)[:, 1])
    t = np.linspace(inner.min(), inner.max(), 401)
    g = reference.edge(B[0, 0], t)
    assert g.min() > 0
    r2_exp, fit_exp = reference.affine_r2(np.log(g), t)
    print(f"log(edge out) ~ affine: R^2 {r2_exp:.4f}")
    assert r2_exp > 0.99
    return s, fit_sin, fit_sq, t, g, fit_exp


def draw(s, fit_sin, fit_sq, t, g, fit_exp, A, B):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), dpi=160)
    panels = [
        (reference.edge(A[0, 0], s), fit_sin[0] * np.sin(np.pi * s) + fit_sin[1],
         "inner edge of x -- affine sin(pi x)"),
        (reference.edge(A[0, 1], s), fit_sq[0] * s**2 + fit_sq[1],
         "inner edge of y -- affine y^2"),
        (None, None, "outer edge -- an exponential"),
    ]
    for ax, (f, fit, title) in zip(axes, panels):
        if f is not None:
            ax.plot(s, f, lw=2, label="learned")
            ax.plot(s, fit, "--", lw=1.5, label="formula part")
        else:
            ax.plot(t, g, lw=2, label="learned")
            ax.plot(t, np.exp(fit_exp[0] * t + fit_exp[1]), "--", lw=1.5,
                    label="exp(affine)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle("A 27-parameter KAN recovers every part of exp(sin(pi x) + y^2) as a readable curve")
    fig.tight_layout()
    fig.savefig(here / "kan.png")
    print(f"wrote {here / 'kan.png'}")


if __name__ == "__main__":
    A, B = solve()
    draw(*check(A, B), A, B)
