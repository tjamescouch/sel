"""Solve the 3D supercritical cubic NLS self-similar collapse profile in
nls3d.sel -- the complex profile Q(y) and BOTH nonlinear eigenvalues (peak
amplitude A, collapse rate b) jointly -- for three branches, verify each
against independent SciPy RK45 shooting + root-finding, and draw the profiles
and the physical-space collapse (nls3d.png).

    python examples/files/nls3d/run.py              # writes nls3d.png
    python examples/files/nls3d/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent


def solve():
    src = (here / "nls3d.sel").read_text()
    witnesses = {}
    t0 = time.time()
    for name, L, A0, b0, d, _label in reference.BRANCHES:
        w = sel.Program(src).edit(L=f"L = {L}", A0=f"A0 = {A0}",
                                  b0=f"b0 = {b0}", d=f"d = {d}").run(
            "nls3d_far" if name == "branch2" else "nls3d")
        assert w.converged, (name, w.note)
        witnesses[name] = w
        print(f"{name:<8} obj={w.objective:.2e}  A={float(w['A']):.7f}  b={float(w['b']):.7f}")
    print(f"[{time.time() - t0:.1f} s for all three]")
    return witnesses


def check(witnesses):
    tols = {"ground": (1e-2, 1e-2, 1e-2),        # L = 10 truncates the tail: ~4e-3 observed
            "branch1": (5e-4, 1e-4, 5e-4),       # observed 4e-5 / 9e-6 / 4e-5
            "branch2": (1e-6, 1e-6, 1e-4)}       # observed 3e-8 / 2e-8 / 2e-6
    for name, L, _A0, _b0, d, _label in reference.BRANCHES:
        w = witnesses[name]
        A_sel, b_sel = float(w["A"]), float(w["b"])
        A_ref, b_ref = reference.shoot(A_sel, b_sel, L)
        ys = np.linspace(reference.Y0, L, 241)
        u_sel, w_sel = reference.sel_profile(w, L, ys, d)
        u_ref, w_ref = reference.profile(A_ref, b_ref, L, ys)
        dA, db = abs(A_sel - A_ref), abs(b_sel - b_ref)
        dQ = float(np.max(np.hypot(u_sel - u_ref, w_sel - w_ref)))
        tA, tb, tQ = tols[name]
        assert dA < tA, (name, dA)
        assert db < tb, (name, db)
        assert dQ < tQ, (name, dQ)
        print(f"{name:<8} |dA|={dA:.1e}  |db|={db:.1e}  max|dQ|={dQ:.1e}")


def draw(witnesses):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.5), dpi=170)
    colors = ["#457b9d", "#e76f51", "#2a9d8f"]

    # Panel 1: |Q|(y) for the three branches, SEL vs shooting
    ax = axes[0]
    for (name, L, _a, _b, d, label), col in zip(reference.BRANCHES, colors):
        w = witnesses[name]
        ys = np.linspace(reference.Y0, L, 241)
        u_sel, w_sel = reference.sel_profile(w, L, ys, d)
        A_ref, b_ref = reference.shoot(float(w["A"]), float(w["b"]), L)
        u_ref, w_ref = reference.profile(A_ref, b_ref, L, ys)
        ax.plot(ys, np.hypot(u_ref, w_ref), color=col, lw=3.0, alpha=0.28)
        ax.plot(ys, np.hypot(u_sel, w_sel), color=col, lw=1.6,
                label=f"{label}\n  A = {float(w['A']):.4f}, b = {float(w['b']):.4f}")
    ax.set_title("$|Q|(y)$: three branches\n(SEL vs RK45 shooting)", fontsize=10)
    ax.set_xlabel("similarity coordinate $y$", fontsize=9)
    ax.set_ylabel("$|Q(y)|$", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5)
    ax.spines[["top", "right"]].set_visible(False)

    # Panel 2: real and imaginary parts of the ground branch
    ax = axes[1]
    name, L, d = "ground", reference.BRANCHES[0][1], reference.BRANCHES[0][4]
    w = witnesses[name]
    ys = np.linspace(reference.Y0, L, 241)
    u_sel, w_sel = reference.sel_profile(w, L, ys, d)
    ax.axhline(0.0, color="0.75", lw=0.8)
    ax.plot(ys, u_sel, color="#457b9d", lw=1.7, label="Re $Q$ (SEL)")
    ax.plot(ys, w_sel, color="#e76f51", lw=1.7, label="Im $Q$ (SEL)")
    ax.set_title("Ground branch $Q_{1,0}$: the complex profile\n"
                 "$Q'(0)=0$, Im $Q(0)=0$, radiation at $y=L$", fontsize=10)
    ax.set_xlabel("similarity coordinate $y$", fontsize=9)
    ax.set_ylabel("$Q(y)$", fontsize=9)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)

    # Panel 3: physical-space collapse |psi(r, t)| for the ground branch
    #   psi(r, t) = (2b(T-t))^(-1/2 - i/(2b)) Q(r / sqrt(2b(T-t)))
    ax = axes[2]
    b = float(w["b"])
    Qmag = np.hypot(u_sel, w_sel)
    interp = lambda yq: np.interp(np.clip(yq, 0.0, L), ys, Qmag)
    T = 1.0
    t_grid = np.linspace(0.0, 0.995, 200)
    r_grid = np.linspace(0.0, 3.0, 220)
    TT, RR = np.meshgrid(t_grid, r_grid, indexing="ij")
    S = 2.0 * b * (T - TT)
    YY = RR / np.sqrt(S)
    # beyond the computed window Q decays like 1/y: extend with that tail
    Qfar = Qmag[-1] * (L / np.maximum(YY, L))
    PSI = S ** -0.5 * np.where(YY <= L, interp(YY), Qfar)
    im = ax.pcolormesh(r_grid, t_grid, np.log1p(PSI), cmap="inferno", shading="auto")
    ax.plot(0.0, T, "*", color="#48cae4", ms=11, clip_on=False)
    ax.set_title("Wave collapse $|\\psi(r, t)|$, ground branch\n"
                 "$\\psi = (2b(T\\!-\\!t))^{-1/2 - i/(2b)}\\, Q(r/\\sqrt{2b(T\\!-\\!t)})$",
                 fontsize=10)
    ax.set_xlabel("radius $r$", fontsize=9)
    ax.set_ylabel("time $t \\to T$", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle("3D supercritical NLS self-similar collapse: profile + two nonlinear "
                 "eigenvalues as one selection", fontsize=11.5, y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = here / "nls3d.png"
    fig.savefig(out, dpi=170)
    plt.close(fig)
    print(f"wrote {out.relative_to(here.parent.parent)}")


if __name__ == "__main__":
    w = solve()
    check(w)
    if "--no-plot" not in sys.argv:
        draw(w)
