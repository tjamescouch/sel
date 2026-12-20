"""Reconstruct a CT slice three ways from ct.sel and check each against an
independent NumPy/SciPy reference.

    python examples/files/ct/run.py              # writes ct.png
    python examples/files/ct/run.py --no-plot
"""
import pathlib
import sys

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent


def solve():
    d = reference.make_data()
    prog = sel.Program((here / "ct.sel").read_text(), data=d)
    wit = {k: prog.run(k) for k in ("ridge", "tvct")}
    out = {k: np.asarray(prog[k]) for k in ("blur", "fbp")}
    out.update({k: np.asarray(w["x"]) for k, w in wit.items()})
    for w in wit.values():
        print(w)
    return d, prog, wit, out


def check(d, prog, wit, out):
    truth = reference.phantom()
    A = reference.projector(d)
    gap = {"projector": np.max(np.abs(np.asarray(prog["A"]).reshape(A.shape) - A)),
           "fbp vs FFT": np.max(np.abs(out["fbp"] - reference.fbp(d, A))),
           "ridge vs normal equations": np.max(np.abs(out["ridge"] - reference.ridge(d, A)))}
    x, fun = reference.tv(d, A)
    gap["tv image vs scipy"] = np.max(np.abs(out["tvct"] - x))
    gap["tv objective vs scipy"] = abs(wit["tvct"].objective - fun)
    for k, g in gap.items():
        print(f"{k:<28}{g:.1e}")
        assert g < (1e-5 if k.startswith("tv") else 1e-10), (k, g)
    assert wit["ridge"].converged
    rmse = {k: float(np.sqrt(np.mean((out[k] - truth) ** 2))) for k in ("fbp", "ridge", "tvct")}
    print("rmse", {k: round(v, 5) for k, v in rmse.items()})
    assert rmse["tvct"] < 0.7 * min(rmse["fbp"], rmse["ridge"])
    return truth, rmse


def draw(d, out, truth, rmse):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    fig, ax = plt.subplots(2, 3, figsize=(10.5, 7.4), dpi=150, layout="constrained")
    show = dict(cmap="gray", vmin=0, vmax=0.1)
    ax[0, 0].imshow(truth, **show); ax[0, 0].set_title("Phantom")
    ax[0, 1].imshow(-np.log(d["I"] / d["I0"]), cmap="gray", aspect="auto")
    ax[0, 1].set_title(f"Sinogram: {d['V']} views, {d['I0']:.0f} photons per ray")
    ax[0, 1].set_xlabel("detector bin"); ax[0, 1].set_ylabel("view")
    ax[0, 2].imshow(out["blur"], cmap="gray"); ax[0, 2].set_title("Backprojection, no ramp\n(own grey scale)")
    for a, k, t in zip(ax[1], ("fbp", "ridge", "tvct"),
                       ("Filtered backprojection", "argmin, ridge", "argmin, TV, x >= 0")):
        a.imshow(out[k], **show); a.set_title(f"{t}\nRMSE {rmse[k]:.4f}")
    for a in ax.flat:
        if a is not ax[0, 1]:
            a.set_xticks([]); a.set_yticks([])
    fig.savefig(here / "ct.png")
    print("wrote ct.png")


if __name__ == "__main__":
    d, prog, wit, out = solve()
    truth, rmse = check(d, prog, wit, out)
    if "--no-plot" not in sys.argv:
        draw(d, out, truth, rmse)
