"""Solve the self-similar blow-up PDE + eigenvalue family in blowup.sel, verify
each mode's profile and eigenvalue against independent RK45 shooting, and draw
the modes + finite-time collapse picture (blowup.png).

    python examples/files/blowup/run.py              # writes blowup.png
    python examples/files/blowup/run.py --no-plot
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
    plt.style.use("dark_background")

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
    colors = ["#6fb1dc", "#e76f51", "#2a9d8f"]

    # Panel 1: The three self-similar profiles F_k(y) and discovered eigenvalues
    ax = axes[0]
    ax.axhline(0.0, color="0.35", lw=0.8)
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
    cmap_t = plt.cm.plasma(np.linspace(0.3, 0.95, len(ts)))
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


# ------------------------------------------------------------- the ladder
# One sweep finds the whole family (blow-up ladder report, 17 Dec 2026):
# lam held fixed as data turns the mode hunt into a 1-D landscape, and
# every dip of min over v of res(v, lam) is polished by the joint
# selection, v and lam free together, seeded from the dip. Cold starts
# throughout: no per-mode bounds, no tuned seeds.
LADDER_WINDOW = (-40.0, 30.0)
LADDER_STEP = 0.5


def ladder(window=LADDER_WINDOW, step=LADDER_STEP):
    t0 = time.time()
    prog = sel.Program((here / "blowup.sel").read_text())
    lams = np.round(np.arange(window[0], window[1] + 0.5 * step, step), 10)
    s = prog.sweep("scan", lam0=[float(l) for l in lams])
    obj = np.asarray(s.objective, dtype=float)
    dips = [i for i in range(1, len(lams) - 1)
            if obj[i] < obj[i - 1] and obj[i] <= obj[i + 1]]
    found = []
    for i in dips:
        c = np.asarray(s.witnesses[i]["vs"].coefficients, dtype=float)
        seed = np.zeros(44)
        seed[:c.size] = c
        w = prog.run("polish", start={"vp": seed, "lamp": float(lams[i])})
        # a mode is a dip the joint solve certifies AND whose equation
        # verdict reads satisfied -- "converged" alone is only a
        # stationary point of the best fit
        sat = bool(w.residuals) and w.residuals[0][2] is True
        lam = float(w["lamp"])
        if w.converged and sat and all(abs(lam - l0) > 1e-3 for l0, _ in found):
            found.append((lam, w))
    found.sort(key=lambda m: m[0])
    print(f"ladder: {len(lams)} lam values, {len(dips)} dips -> "
          f"{len(found)} modes in {time.time() - t0:.1f} s")
    return lams, obj, found


def check_ladder(found):
    """Every polished mode matches RK45 shooting; the sweep finds exactly
    the seven small-amplitude modes, and the three it misses are the
    large-amplitude ones (the README claims both)."""
    refs = reference.all_modes(-40.0, 40.0)
    assert len(refs) == 10, len(refs)
    ys = np.linspace(0.0, reference.L, 121)
    matched = []
    for lam, w in found:
        near = min(refs, key=lambda r: abs(r - lam))
        lam_ref, F_ref = reference.exact_mode((near - 0.05, near + 0.05), ys)
        d_lam = abs(lam - lam_ref)
        F_sel = reference.sel_profile(w, ys, vname="vp")
        d_F = float(np.max(np.abs(F_sel - F_ref)))
        assert d_lam < 1e-6, (lam, d_lam)
        assert d_F < 1e-6 * max(float(np.max(np.abs(F_ref))), 1.0), (lam, d_F)
        matched.append(lam_ref)
        print(f"  lam = {lam:+.6f}   |d_lam| = {d_lam:.1e}   max|dF| = {d_F:.1e}")
    missed = [r for r in refs if all(abs(r - m) > 1e-3 for m in matched)]
    assert len(matched) == 7 and len(missed) == 3, (len(matched), len(missed))
    assert all(r > 7.0 for r in missed), missed
    print("  missed (no dip, large amplitude):",
          ", ".join(f"{r:.5f}" for r in missed))
    return refs, missed


def draw_ladder(lams, obj, found, refs, missed):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("default")            # a chart to read values from

    fig = plt.figure(figsize=(16.0, 6.6), dpi=150)
    gs = fig.add_gridspec(2, 7, height_ratios=[1.15, 1.0],
                          hspace=0.52, wspace=0.5)
    ax = fig.add_subplot(gs[0, :])
    ax.semilogy(lams, np.maximum(obj, 1e-16), color="#1f77b4", lw=1.6)
    for r in refs:
        hit = r not in missed
        ax.axvline(r, color="0.45" if hit else "0.72", lw=0.9,
                   ls="-" if hit else (0, (4, 3)), zorder=0)
        ax.annotate(f"{r:.2f}", (r, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, 4), textcoords="offset points", ha="center",
                    fontsize=7.5, color="0.25" if hit else "0.55")
    ax.set_xlabel("eigenvalue $\\lambda$, held fixed as data", fontsize=9)
    ax.set_ylabel("$\\min_v\\ \\mathrm{res}(v, \\lambda)$", fontsize=9)
    ax.set_title("one sweep turns the mode hunt into a 1-D landscape: "
                 "seven dips, seven modes; the three dashed eigenvalues "
                 "leave no dip", fontsize=10, pad=18)
    ax.spines[["top", "right"]].set_visible(False)

    ys = np.linspace(0.0, reference.L, 121)
    for k, (lam, w) in enumerate(found):
        axp = fig.add_subplot(gs[1, k])
        near = min(refs, key=lambda r: abs(r - lam))
        _, F_ref = reference.exact_mode((near - 0.05, near + 0.05), ys)
        F_sel = reference.sel_profile(w, ys, vname="vp")
        axp.plot(ys, F_ref, color="0.75", lw=3.0)
        axp.plot(ys, F_sel, color="#1f77b4", lw=1.3)
        axp.axhline(0.0, color="0.88", lw=0.7, zorder=0)
        axp.set_title(f"$\\lambda$ = {lam:.5f}", fontsize=8.5)
        axp.tick_params(labelsize=7)
        axp.spines[["top", "right"]].set_visible(False)
        if k == 0:
            axp.set_ylabel("$F(y)$", fontsize=8.5)
        axp.set_xlabel("$y$", fontsize=8.5)
    fig.suptitle("the blow-up ladder from one cold sweep + a joint polish "
                 "per dip, each mode matching RK45 shooting", fontsize=11.5)
    out = here / "blowup_ladder.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out.relative_to(here.parent.parent)}")


if __name__ == "__main__":
    w = solve()
    check(w)
    if "--no-plot" not in sys.argv:
        draw(w)
    if "--no-ladder" not in sys.argv:
        lams, obj, found = ladder()
        refs, missed = check_ladder(found)
        if "--no-plot" not in sys.argv:
            draw_ladder(lams, obj, found, refs, missed)
