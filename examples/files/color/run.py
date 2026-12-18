"""Upsample three target colors to full reflectance spectra -- the
smoothest physically realizable metamer for each -- and check every
spectrum against the closed-form solve in reference.py: the tristimulus
integrals land on their targets, the curve stays strictly inside [0, 1],
and both the shape and the smoothness energy match the QP's answer.

    python examples/files/color/run.py              # writes color.png
    python examples/files/color/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
TS = np.linspace(0.0, 1.0, 601)


def spectrum(w):
    R = w["R"]
    return np.array([float(R(t)) for t in TS])


# ---------------------------------------------------------------- solve

def solve():
    src = (here / "upsample.sel").read_text()
    t0 = time.time()
    out = {}
    for name, (Xt, Yt, Zt) in reference.TARGETS.items():
        # the targets are definitions in the program (coral is the
        # default), so each solve replaces them rather than shadowing
        w = sel.Program(src).edit(Xt=f"Xt = {Xt}", Yt=f"Yt = {Yt}",
                                  Zt=f"Zt = {Zt}").run("upsample")
        print(w)
        out[name] = (w, spectrum(w))
    print(f"[{time.time() - t0:.1f} s for all three]")
    return out


# ---------------------------------------------------------------- check

def check(out):
    for name, (w, R) in out.items():
        target = np.array(reference.TARGETS[name])
        assert w.converged and w.violation < 1e-6, (name, w.violation)

        # the three integrals land on the target color
        err = np.abs(reference.xyz(TS, R) - target).max()
        assert err < 1e-5, (name, err)

        # a real reflectance, and strictly inside the box -- which is what
        # licenses checking against the equality-only closed form
        assert 0.0 < R.min() and R.max() < 1.0, (name, R.min(), R.max())

        # shape and smoothness energy match the QP solved independently
        R_ref, obj_ref = reference.upsample(target)
        d = np.abs(R - np.interp(TS, reference.T, R_ref)).max()
        assert d < 2e-3, (name, d)
        assert abs(w.objective - obj_ref) / obj_ref < 1e-3, (name, w.objective, obj_ref)
        print(f"{name}: XYZ to {err:.1e}, shape to {d:.1e}, "
              f"energy {w.objective:.6f} vs QP {obj_ref:.6f}, "
              f"R in [{R.min():.3f}, {R.max():.3f}]")


# ---------------------------------------------------------------- draw

def draw(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=160,
                             gridspec_kw={"width_ratios": [1, 1.6]})

    ax = axes[0]
    for c, label, color in zip(reference.cmfs(TS), ("x̄ (red + violet lobe)", "ȳ (luminance)", "z̄ (blue)"),
                               ("#c1121f", "#588157", "#2a6f97")):
        ax.plot(TS, c, color=color, lw=1.6, label=label)
        ax.fill_between(TS, c, color=color, alpha=0.12)
    ax.set_title("the three color-matching lobes\n(a color is three integrals of R)",
                 fontsize=10)
    ax.set_xlabel("t   (400nm → 700nm)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    for name, (w, R) in out.items():
        target = reference.TARGETS[name]
        R_ref, _ = reference.upsample(np.array(target))
        swatch = reference.srgb(target)
        ax.plot(reference.T, R_ref, color="0.6", lw=3.2)
        ax.plot(TS[::20], R[::20], "o", color=swatch, ms=5,
                label=f"{name}  ({target[0]:g}, {target[1]:g}, {target[2]:g})")
    ax.axhline(0.0, color="0.85", lw=0.8)
    ax.axhline(1.0, color="0.85", lw=0.8, ls=":")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("t   (400nm → 700nm)")
    ax.set_ylabel("R(t)")
    ax.set_title("sel's spectra (dots, drawn in their own color)\n"
                 "on the closed-form smoothest metamer (grey)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, title="target XYZ", title_fontsize=8)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("spectral upsampling: the smoothest reflectance in [0, 1] "
                 "that lands on each target color", fontsize=11)
    fig.tight_layout()
    fig.savefig(here / "color.png")
    print(f"wrote {here / 'color.png'}")


if __name__ == "__main__":
    out = solve()
    check(out)
    if "--no-plot" not in sys.argv:
        draw(out)
