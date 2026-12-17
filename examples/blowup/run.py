"""Solve the self-similar blow-up PDE + eigenvalue family in blowup.sel, verify
each mode's profile and eigenvalue against independent RK45 shooting, and draw
the modes + finite-time collapse picture (blowup.png).

    python examples/blowup/run.py              # writes blowup.png
    python examples/blowup/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent


def solve():
    t0 = time.time()
    prog = sel.Program((here / "blowup.sel").read_text())
    assert float(prog.eval("L")) == reference.L and float(prog.eval("A")) == reference.A
    witnesses = {}
    for name, _br, _label in reference.MODES:
        w = prog.run(name)
        witnesses[name] = w
        print(f"{name:<6} obj={w.objective:.2e}  lam={float(w['lam']):.8f}")
    print(f"[{time.time() - t0:.1f} s for all three]")
    return witnesses


def check(witnesses):
    ys = np.linspace(0.0, reference.L, 121)
    tols = {"mode0": (2e-4, 2e-3), "mode1": (1e-8, 1e-6), "mode2": (5e-6, 1e-4)}
    for name, bracket, _ in reference.MODES:
        w = witnesses[name]
        lam_sel = float(w["lam"])
        F_sel = reference.sel_profile(w, ys)
        lam_ref, F_ref = reference.exact_mode(bracket, ys)
        d_lam = abs(lam_sel - lam_ref)
        d_F = float(np.max(np.abs(F_sel - F_ref)))
        tol_lam, tol_F = tols[name]
        assert d_lam < tol_lam, (name, d_lam)
        assert d_F < tol_F, (name, d_F)
        print(f"{name:<6} |d_lam|={d_lam:.2e}  max|dF|={d_F:.2e}")


def draw(witnesses):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), dpi=170)
    ys = np.linspace(0.0, reference.L, 121)
    # Precompute fast interpolants for plotting
    interps = {
        name: (lambda F_arr: (lambda yq: np.interp(np.clip(yq, 0.0, reference.L), ys, F_arr)))(
            reference.sel_profile(witnesses[name], ys)
        )
        for name, _, _ in reference.MODES
    }
    y_full = np.concatenate([-ys[::-1], ys[1:]])
    colors = ["#457b9d", "#e76f51", "#2a9d8f"]

    # Panel 1: The three self-similar profiles F_k(y) and discovered eigenvalues
    ax = axes[0]
    ax.axhline(0.0, color="0.75", lw=0.8)
    for (name, bracket, label), col in zip(reference.MODES, colors):
        w = witnesses[name]
        lam_sel = float(w["lam"])
        F_sel = interps[name](ys)
        _, F_ref = reference.exact_mode(bracket, ys)
        F_full_sel = np.concatenate([F_sel[::-1], F_sel[1:]])
        F_full_ref = np.concatenate([F_ref[::-1], F_ref[1:]])
        ax.plot(y_full, F_full_ref, color=col, lw=3.0, alpha=0.28)
        ax.plot(y_full, F_full_sel, color=col, lw=1.6,
                label=f"{label}\n  λ = {lam_sel:.4f}")
    ax.set_title("Self-similar profiles $F_k(y)$\n(SEL vs RK45 shooting)", fontsize=10)
    ax.set_xlabel("similarity coordinate $y$", fontsize=9)
    ax.set_ylabel("$F(y)$", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, loc="lower center")
    ax.spines[["top", "right"]].set_visible(False)

    # Panel 2: Physical space-time blow-up u(x, t) = (T - t)^(-lam1) F1(x / sqrt(T - t))
    ax = axes[1]
    w1 = witnesses["mode1"]
    lam1 = float(w1["lam"])
    xs = np.linspace(-2.5, 2.5, 400)
    ts = [0.0, 0.55, 0.80, 0.91, 0.96]
    cmap_t = plt.cm.plasma(np.linspace(0.15, 0.88, len(ts)))
    for t_val, col in zip(ts, cmap_t):
        dt = 1.0 - t_val
        y_scaled = np.clip(np.abs(xs) / np.sqrt(dt), 0.0, reference.L)
        F_vals = np.where(np.abs(xs) / np.sqrt(dt) <= reference.L,
                          interps['mode1'](y_scaled), 0.0)
        u_vals = (dt ** (-lam1)) * F_vals
        ax.plot(xs, u_vals, color=col, lw=1.7, label=f"t = {t_val:.2f}")
    ax.set_title(f"Finite-time collapse ($T = 1$, mode 1)\n$u(x,t) = (1-t)^{{-\\lambda_1}} F_1(x/\\sqrt{{1-t}})$", fontsize=10)
    ax.set_xlabel("physical space $x$", fontsize=9)
    ax.set_ylabel("$u(x, t)$", fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)

    # Panel 3: Space-time blow-up cone log(1 + |u(x, t)|)
    ax = axes[2]
    t_grid = np.linspace(0.0, 0.985, 180)
    x_grid = np.linspace(-2.5, 2.5, 220)
    TT, XX = np.meshgrid(t_grid, x_grid, indexing="ij")
    DT = 1.0 - TT
    YY = np.abs(XX) / np.sqrt(DT)
    F_grid = np.where(YY <= reference.L, interps['mode1'](YY), 0.0)
    UU = (DT ** (-lam1)) * F_grid
    im = ax.pcolormesh(x_grid, t_grid, np.log1p(np.abs(UU)), cmap="inferno", shading="auto")
    ax.plot(0.0, 1.0, "*", color="#48cae4", ms=11, clip_on=False)
    ax.set_title("Space-time singularity cone\n$\\log(1 + |u(x, t)|) \\to \\infty$ at $(0, T)$", fontsize=10)
    ax.set_xlabel("physical space $x$", fontsize=9)
    ax.set_ylabel("time $t \\to T=1$", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("Self-similar blow-up as a joint PDE + eigenvalue selection in SEL", fontsize=11.5, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = here / "blowup.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out.relative_to(here.parent.parent)}")


if __name__ == "__main__":
    w = solve()
    check(w)
    if "--no-plot" not in sys.argv:
        draw(w)
