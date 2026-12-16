"""Finite-horizon LQR: one argmin over the control sequence, against the
classic backward Riccati recursion run independently in reference.py.

    python examples/lqr/run.py            # ~2 s; writes lqr.png
    python examples/lqr/run.py --no-plot
"""
import argparse
import pathlib

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent


def solve():
    w = sel.Program((here / "lqr.sel").read_text(),
                    data=dict(H=reference.H, A=reference.A, B=reference.B,
                              Q=reference.Q, R=reference.R, Qf=reference.QF,
                              x0=reference.X0)).run("lqr")
    print(w)
    return w


def check(w):
    u_sel = np.asarray(w["u"]).reshape(reference.H)
    u_ref = reference.riccati_controls()
    x_sel, obj_sel = reference.rollout(u_sel)
    x_ref, obj_ref = reference.rollout(u_ref)
    gap = {
        "controls vs riccati": float(np.abs(u_sel - u_ref).max()),
        "trajectory vs riccati": float(np.abs(x_sel - x_ref).max()),
        "objective vs riccati": abs(obj_sel - obj_ref),
    }
    for k, g in gap.items():
        print(f"{k:<24}{g:.1e}")
        assert g < 1e-9, (k, g)
    assert w.converged
    # strictly convex quadratic: newton's first step solves it
    assert w.iterations <= 3, w.iterations
    print(f"u[0] = {u_sel[0]:.6f}, terminal x = ({x_sel[-1][0]:.2e}, "
          f"{x_sel[-1][1]:.2e}), objective {obj_sel:.6f}")
    return u_sel, x_sel


def draw(u_sel, x_sel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts = np.arange(reference.H + 1) * reference.DT
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(10, 3.6))
    a0.plot(ts, x_sel[:, 0], lw=2, label="position")
    a0.plot(ts, x_sel[:, 1], lw=2, label="velocity")
    a0.axhline(0.0, color="0.8", lw=0.8)
    a0.set_xlabel("t [s]")
    a0.set_title("the argmin's trajectory")
    a0.legend(frameon=False)
    a1.step(ts[:-1], u_sel, where="post", lw=2, color="#d62728",
            label="u (argmin)")
    a1.step(ts[:-1], reference.riccati_controls(), where="post", lw=1,
            color="k", ls="--", label="u (Riccati DP)")
    a1.axhline(0.0, color="0.8", lw=0.8)
    a1.set_xlabel("t [s]")
    a1.set_title("controls: one argmin == dynamic programming")
    a1.legend(frameon=False)
    for a in (a0, a1):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = here / "lqr.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()
    w = solve()
    u_sel, x_sel = check(w)
    if not args.no_plot:
        draw(u_sel, x_sel)
