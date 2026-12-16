"""Solve the 3D Navier-Stokes Burgers-Rott vortex family in SEL, check each
regime against the exact closed form, and draw the teal-to-orange 3D inward-
spiraling, axially-stretching vortex diagram (vortex.png).

    python examples/vortex/run.py              # writes vortex.png
    python examples/vortex/run.py --no-plot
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
    data = dict(
        gam=reference.GAM,
        nu_low=0.25,
        nu_mid=0.06,
        nu_high=0.02,
    )
    prog = sel.Program((here / "vortex.sel").read_text(), data=data)
    witnesses = {}
    for name, _nu, _label in reference.REGIMES:
        w = prog.run(name)
        witnesses[name] = w
        print(f"{name:<10} converged={w.converged}  obj={w.objective:.2e}")
    print(f"[{time.time() - t0:.1f} s for all three]")
    return witnesses


def check(witnesses):
    rs = np.linspace(0.02, 1.0, 200)
    peak_swirl = []
    tols = {"viscous": 1e-8, "balanced": 1e-6, "stretched": 2e-4}
    for name, nu, _ in reference.REGIMES:
        w = witnesses[name]
        assert w.converged, f"{name} did not converge"
        v = w['v']
        g_sel = rs**2 + rs * (1.0 - rs) * np.array([float(v(float(r))) for r in rs])
        g_ref = reference.burgers_rott_g(rs, reference.GAM, nu)
        err = float(np.max(np.abs(g_sel - g_ref)))
        assert err < tols[name], (name, err)
        peak_swirl.append(float(np.max(g_sel / rs)))
        print(f"{name:<10} max|dg| = {err:.2e}, peak u_theta = {peak_swirl[-1]:.2f}")

    # Vortex stretching spin-up: lower viscosity concentrates rotation & raises peak speed
    assert peak_swirl[0] < peak_swirl[1] < peak_swirl[2], peak_swirl


def draw(witnesses):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from mpl_toolkits.mplot3d.art3d import Line3DCollection

    # Teal (slow outer rotation) -> cyan -> amber -> bright orange (fast core)
    cmap = LinearSegmentedColormap.from_list(
        "vortex_teal_orange",
        ["#0a4f5c", "#14969e", "#48cae4", "#f4a261", "#ff6b1a", "#ff3b00"],
    )

    fig = plt.figure(figsize=(16.0, 5.2), dpi=180, facecolor="#070b12")
    gs = fig.add_gridspec(1, 4, width_ratios=[1.15, 1.15, 1.15, 0.95], wspace=0.08)

    # Seed rings above and below the dividing plane z = 0
    angles = np.linspace(0, 2 * np.pi, 14, endpoint=False)
    seeds = []
    for z0 in (0.07, -0.07):
        for r0 in (0.88, 0.62):
            for th in angles + (0.15 if r0 < 0.7 else 0.0):
                seeds.append((r0 * np.cos(th), r0 * np.sin(th), z0))

    # Global color scale across all three regimes so spin-up is directly comparable
    norm = Normalize(vmin=0.8, vmax=14.0)

    for idx, (name, nu, title) in enumerate(reference.REGIMES):
        ax = fig.add_subplot(gs[0, idx], projection="3d", facecolor="#070b12")
        g_fn = reference.sel_circulation(witnesses[name])

        # Subtle dividing-plane reference ring
        ring_th = np.linspace(0, 2 * np.pi, 120)
        ax.plot(0.9 * np.cos(ring_th), 0.9 * np.sin(ring_th), np.zeros_like(ring_th),
                color="#1c2a3a", lw=0.8, ls="--")
        # Central vortex axis
        ax.plot([0, 0], [0, 0], [-1.05, 1.05], color="#2a3f54", lw=0.9, alpha=0.6)

        for x0 in seeds:
            pts, omega = reference.integrate_streamline(x0, g_fn, reference.GAM, t_max=1.35)
            # Clip z to [-1.05, 1.05] for a clean frame
            keep = np.abs(pts[:, 2]) <= 1.05
            pts, omega = pts[keep], omega[keep]
            if len(pts) < 3:
                continue
            segs = np.stack([pts[:-1], pts[1:]], axis=1)
            seg_c = 0.5 * (omega[:-1] + omega[1:])
            lc = Line3DCollection(segs, cmap=cmap, norm=norm, linewidths=1.35, alpha=0.88)
            lc.set_array(seg_c)
            ax.add_collection3d(lc)

        ax.set_xlim(-0.95, 0.95)
        ax.set_ylim(-0.95, 0.95)
        ax.set_zlim(-1.05, 1.05)
        ax.view_init(elev=22, azim=-52)
        ax.set_axis_off()
        ax.set_title(title, color="#e6edf3", fontsize=9.8, pad=2)

    # Panel 4: Radial swirl speed u_theta(r) = g(r) / r vs exact closed form
    ax4 = fig.add_subplot(gs[0, 3], facecolor="#0d131f")
    rs = np.linspace(0.02, 1.0, 250)
    colors = ["#2ec4b6", "#f4a261", "#ff5400"]
    for (name, nu, _), col in zip(reference.REGIMES, colors):
        g_fn = reference.sel_circulation(witnesses[name])
        u_sel = g_fn(rs) / rs
        u_ref = reference.burgers_rott_g(rs, reference.GAM, nu) / rs
        ax4.plot(rs, u_ref, color=col, lw=2.2, alpha=0.35)
        ax4.plot(rs, u_sel, color=col, lw=1.6, ls="-", label=f"{name} (ν={nu})")

    ax4.set_title("Swirl profile $u_\\theta(r) = g(r)/r$\n(SEL vs exact Navier-Stokes)",
                  color="#e6edf3", fontsize=9.5, pad=8)
    ax4.set_xlabel("radius r", color="#9fb0c0", fontsize=8.5)
    ax4.set_ylabel("tangential speed $u_\\theta$", color="#9fb0c0", fontsize=8.5)
    ax4.tick_params(colors="#9fb0c0", labelsize=8)
    for sp in ("bottom", "left"):
        ax4.spines[sp].set_color("#2a3a4d")
    for sp in ("top", "right"):
        ax4.spines[sp].set_visible(False)
    ax4.legend(frameon=False, fontsize=8, labelcolor="#e6edf3", loc="upper right")

    fig.suptitle(
        "3D Navier-Stokes Burgers-Rott vortex: inward spiral + axial stretching (teal = slow, orange = fast core)",
        color="#f0f6fc", fontsize=11.5, y=0.96,
    )
    fig.subplots_adjust(left=0.01, right=0.97, top=0.86, bottom=0.12)
    out = here / "vortex.png"
    fig.savefig(out, dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {out.relative_to(here.parent.parent)}")


if __name__ == "__main__":
    w = solve()
    check(w)
    if "--no-plot" not in sys.argv:
        draw(w)
