"""Solve Newton's minimal-resistance nose cone, check it against the
exact 1685 solution, and render the body of revolution.

    python examples/files/nosecone/run.py           # ~10 s; writes nosecone.png
    python examples/files/nosecone/run.py --no-plot
"""
import importlib.util
import pathlib
import sys
import time

import numpy as np

import sel

here = pathlib.Path(__file__).parent

# each example ships its own reference.py; load this one under a unique
# module name so several examples can run in one pytest process
_spec = importlib.util.spec_from_file_location("nosecone_reference",
                                               here / "reference.py")
ref = importlib.util.module_from_spec(_spec)
sys.modules["nosecone_reference"] = ref
_spec.loader.exec_module(ref)

H = 1.5
SS = np.linspace(0.0, 1.0, 400)


def solve():
    p = sel.Program((here / "nosecone.sel").read_text()).edit(H=f"H = {H}")
    t0 = time.time()
    w = p.run("cone")
    assert w.converged, w.note
    r0 = 0.5 * (1.0 + np.tanh(float(np.asarray(w.values["c"]))))
    q = np.asarray(w.fn("q")(SS))
    y_flank = H * (1.0 - SS) + SS * (1.0 - SS) * q
    print(f"cone: drag {float(w.objective):.6f}, converged, "
          f"r0 = {r0:.4f} ({time.time() - t0:.1f} s)")
    return dict(drag=float(w.objective), r0=r0, y_flank=y_flank, w=w)


def profile(out, rs):
    """y(r) on any grid, flat disk stitched to the solved flank."""
    r0 = out["r0"]
    s = np.clip((rs - r0) / (1.0 - r0), 0.0, 1.0)
    y = np.interp(s, SS, out["y_flank"])
    return np.where(rs <= r0, H, y)


def check(out):
    T, r0_ex, d_ex = ref.exact(H)
    # the solved drag and flat-nose radius sit on the exact 1685 values
    assert abs(out["drag"] - d_ex) < 1e-4, (out["drag"], d_ex)
    assert abs(out["r0"] - r0_ex) < 1e-3, (out["r0"], r0_ex)
    # Newton's 45-degree shoulder condition, found rather than imposed:
    # the flank leaves the disk with dy/dr = -1
    slope = (np.gradient(out["y_flank"], SS)[0]) / (1.0 - out["r0"])
    assert abs(slope + 1.0) < 0.02, slope
    # the whole profile hugs the exact curve
    r_ex, y_ex = ref.exact_profile(H)
    gap = np.max(np.abs(profile(out, r_ex) - y_ex))
    assert gap < 5e-3, gap
    # it beats the textbook alternatives, whose drags are checked too:
    # the sharp cone analytically, the parabolic ogive by quadrature
    rs = np.linspace(0, 1, 2000)
    d_cone = 1.0 / (1.0 + H * H)
    assert abs(ref.drag_of_profile(rs, H * (1 - rs)) - d_cone) < 2e-3
    d_para = ref.drag_of_profile(rs, H * (1 - rs ** 2))
    assert out["drag"] < d_para < d_cone
    print(f"check: drag {out['drag']:.6f} vs exact {d_ex:.6f}, "
          f"r0 {out['r0']:.4f} vs {r0_ex:.4f}, shoulder slope "
          f"{slope:.3f}, profile within {gap:.1e}; beats ogive "
          f"{d_para:.4f} and cone {d_cone:.4f}")


def draw(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LightSource

    rs = np.linspace(0.0, 1.0, 240)
    y_sel = profile(out, rs)
    r_ex, y_ex = ref.exact_profile(H)
    _, r0_ex, d_ex = ref.exact(H)
    y_cone = H * (1.0 - rs)
    y_para = H * (1.0 - rs ** 2)
    d_cone = 1.0 / (1.0 + H * H)
    d_para = ref.drag_of_profile(np.linspace(0, 1, 2000),
                                 H * (1 - np.linspace(0, 1, 2000) ** 2))
    d_sel, r0 = out["drag"], out["r0"]

    fig = plt.figure(figsize=(13.2, 6.8), facecolor="#0b0e14")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.25, 1.0],
                          height_ratios=[1.15, 0.85])

    ax3d = fig.add_subplot(gs[:, 0], projection="3d", facecolor="#0b0e14")
    theta = np.linspace(0.0, 2.0 * np.pi, 90)
    R_grid, T_grid = np.meshgrid(rs, theta)
    Y_grid = np.tile(y_sel, (len(theta), 1))
    X_grid = R_grid * np.cos(T_grid)
    Z_grid = R_grid * np.sin(T_grid)
    ls = LightSource(azdeg=315, altdeg=42)
    rgb = ls.shade(Y_grid, cmap=plt.cm.cividis, vert_exag=0.6,
                   blend_mode="soft")
    ax3d.plot_surface(X_grid, Z_grid, Y_grid, facecolors=rgb, rstride=1,
                      cstride=2, linewidth=0.0, antialiased=True,
                      shade=False, alpha=0.98)
    ax3d.plot(r0 * np.cos(theta), r0 * np.sin(theta),
              np.full_like(theta, H), color="#fbbf24", lw=1.6, alpha=0.9)
    ax3d.plot(np.cos(theta), np.sin(theta), np.zeros_like(theta),
              color="#38bdf8", lw=1.6, alpha=0.75)
    for angle in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        s_param = np.linspace(0, 1, 80)
        y_flow = H + 0.55 - s_param * (H + 0.85)
        r_body = np.interp(np.clip(y_flow, 0, H), y_sel[::-1], rs[::-1],
                           left=1.0, right=0.0)
        r_flow = np.maximum(0.25 + 0.35 * (s_param ** 1.3),
                            r_body + 0.14 + 0.12 * s_param)
        ax3d.plot(r_flow * np.cos(angle), r_flow * np.sin(angle), y_flow,
                  color="#38bdf8", lw=1.1, alpha=0.45)
    ax3d.view_init(elev=22, azim=38)
    ax3d.set_xlim(-1.35, 1.35)
    ax3d.set_ylim(-1.35, 1.35)
    ax3d.set_zlim(-0.1, H + 0.55)
    ax3d.set_box_aspect((1.0, 1.0, 0.95))
    ax3d.set_axis_off()
    ax3d.set_title(f"the solved body of revolution\n"
                   f"flat nose radius r0 = {r0:.3f}, found not imposed",
                   color="#f1f5f9", fontsize=11.5, fontweight="bold", pad=0)

    mirror = lambda a: np.concatenate([-a[::-1], a])  # noqa: E731
    both = lambda y: np.concatenate([y[::-1], y])     # noqa: E731
    ax_p = fig.add_subplot(gs[0, 1])
    ax_p.set_facecolor("#141923")
    ax_p.plot(mirror(rs), both(y_cone), color="#94a3b8", ls="--", lw=1.6,
              label=f"sharp cone  (C_D = {d_cone:.4f})")
    ax_p.plot(mirror(rs), both(y_para), color="#f472b6", ls="-.", lw=1.8,
              label=f"parabolic ogive  (C_D = {d_para:.4f})")
    ax_p.plot(mirror(r_ex), both(y_ex), color="#fbbf24", lw=3.4, alpha=0.6,
              label=f"exact Newton 1685  (C_D = {d_ex:.4f})")
    ax_p.plot(mirror(rs), both(y_sel), color="#38bdf8", lw=1.6,
              label=f"sel solved  (C_D = {d_sel:.4f})")
    ax_p.fill_between(mirror(rs), 0, both(y_sel), color="#38bdf8",
                      alpha=0.14)
    ax_p.set_title("cross-sections at the same height and base",
                   color="#f1f5f9", fontsize=11, fontweight="bold")
    ax_p.set_xlabel("r", color="#94a3b8")
    ax_p.set_ylabel("y(r)", color="#94a3b8")
    ax_p.set_ylim(-0.08, H + 0.25)
    ax_p.legend(facecolor="#0b0e14", edgecolor="#334155",
                labelcolor="#f1f5f9", fontsize=8.3, loc="lower center")

    ax_b = fig.add_subplot(gs[1, 1])
    ax_b.set_facecolor("#141923")
    labels = ["sharp\ncone", "parabolic\nogive", "sel\nsolved",
              "exact\nNewton"]
    vals = [d_cone, d_para, d_sel, d_ex]
    cols = ["#94a3b8", "#f472b6", "#38bdf8", "#fbbf24"]
    bars = ax_b.bar(labels, vals, color=cols, width=0.58,
                    edgecolor="#0b0e14", lw=1.0)
    for bar, v in zip(bars, vals):
        pct = 100.0 * (v - d_cone) / d_cone
        note = "ref" if abs(v - d_cone) < 1e-9 else f"{pct:+.1f}%"
        ax_b.text(bar.get_x() + bar.get_width() / 2, v + 0.012,
                  f"{v:.4f}\n({note})", ha="center", va="bottom",
                  color="#f1f5f9", fontsize=8.6, fontweight="bold")
    ax_b.set_ylim(0, max(vals) * 1.32)
    ax_b.set_title("drag, lower is better", color="#f1f5f9",
                   fontsize=11, fontweight="bold")
    ax_b.set_ylabel("C_D", color="#94a3b8")
    ax_b.grid(axis="y", color="#232b3b", lw=0.7)

    for ax in (ax_p, ax_b):
        ax.grid(color="#232b3b", lw=0.7)
        ax.tick_params(colors="#94a3b8")
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")

    fig.suptitle("Newton's minimal-resistance nose cone (1685), "
                 "solved with the shoulder as an unknown",
                 color="#f1f5f9", fontsize=14, fontweight="bold", y=0.97)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(here / "nosecone.png", dpi=160,
                facecolor=fig.get_facecolor())
    print(f"wrote {here / 'nosecone.png'}")


if __name__ == "__main__":
    out = solve()
    check(out)
    if "--no-plot" not in sys.argv:
        draw(out)
