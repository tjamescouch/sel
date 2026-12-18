"""Solve the three lowest modes of a uniform and of a centre-loaded string,
check both spectra against an independent finite-difference eigensolve,
synthesise the two plucks, and draw the figure.

    python examples/files/bell/run.py            # ~30 s; writes bell.png + bell.wav
    python examples/files/bell/run.py --no-plot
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
_spec = importlib.util.spec_from_file_location("bell_reference",
                                               here / "reference.py")
ref = importlib.util.module_from_spec(_spec)
sys.modules["bell_reference"] = ref
_spec.loader.exec_module(ref)

BEAD = 0.75
F0 = 220.0
MODES = (("m1", "v1", 1), ("m2", "v2", 2), ("m3", "v3", 3))


def solve_string(bead):
    p = sel.Program((here / "bell.sel").read_text()).edit(bead=f"bead = {bead}")
    omegas, fns = [], []
    for name, var, k in MODES:
        t0 = time.time()
        w = p.run(name, start={var: ref.mode_seed(k)})
        assert w.converged and w.violation < 1e-7, f"bead={bead} {name}: {w.note}"
        omegas.append(float(np.sqrt(2.0 * float(w.objective))))
        fns.append(w[var])
        print(f"bead={bead} {name}: omega = {omegas[-1]:.6f}   ({time.time() - t0:.1f} s)")
    xs = np.linspace(0.0, 1.0, 801)
    modes = []
    for f in fns:
        m = xs * (1.0 - xs) * np.asarray(f(xs))
        if m[np.argmax(np.abs(m))] < 0:
            m = -m                               # the sign of a mode is a gauge
        modes.append(m)
    return np.array(omegas), xs, modes


def solve():
    return {bead: solve_string(bead) for bead in (0.0, BEAD)}


def check(out):
    for bead, (om, xs, modes) in out.items():
        om_fd, x_fd, m_fd = ref.fd_eigs(bead)
        assert np.max(np.abs(om / om_fd - 1.0)) < 1e-4, (bead, om, om_fd)
        # the modes themselves match the FD eigenvectors pointwise
        for m, mf in zip(modes, m_fd.T):
            mi = np.interp(xs, x_fd, mf)
            # an antisymmetric mode's two lobes tie for "largest", so the
            # sign conventions can disagree: compare up to the gauge
            assert min(np.max(np.abs(m - mi)), np.max(np.abs(m + mi))) < 5e-3, bead
        # rho-orthonormality, re-measured by trapezoid
        r = ref.rho(xs, bead)
        for i in range(3):
            for j in range(3):
                g = np.trapezoid(r * modes[i] * modes[j], xs)
                assert abs(g - (1.0 if i == j else 0.0)) < 1e-3, (bead, i, j)
    om_u = out[0.0][0]
    om_b = out[BEAD][0]
    # the uniform string is the harmonic series, omega_k = k pi
    assert np.max(np.abs(om_u / (np.pi * np.array([1, 2, 3])) - 1.0)) < 1e-6
    # the bell claim, quantified: the loaded fundamental (antinode on the
    # load) drops ~15%, the second mode (node on the load) moves ~2%,
    # and the ratios stretch from 1:2:3 to the inharmonic 1:2.30:3.58
    assert om_b[0] / om_u[0] < 0.87
    assert abs(om_b[1] / om_u[1] - 1.0) < 0.03
    assert abs(om_b[1] / om_b[0] - 2.3049) < 1e-3
    assert abs(om_b[2] / om_b[0] - 3.5818) < 1e-3
    # the sound carries the same spectrum: the synthesised note's strongest
    # peaks sit at f0 * ratios
    y, ratios = ref.synth_pluck(om_b, ref.pluck_amps(out[BEAD][2], out[BEAD][1]),
                                f0=F0, dur=2.5, decay=1.1)
    peaks = ref.spectrum_peaks(y)
    want = sorted(F0 * r for r in ratios)
    assert np.max(np.abs(np.array(peaks) - np.array(want))) < 3.0, (peaks, want)
    print("check: FD eigensolve, orthonormality, harmonic 1:2:3, the "
          "bell stretch 1:2.3049:3.5818, and the synthesised spectrum all hold")


def draw(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # the sound: uniform pluck twice, then the bell twice
    sr = 44100
    plucks = {}
    for bead, (om, xs, modes) in out.items():
        amps = ref.pluck_amps(modes, xs)
        dur, dec = (1.8, 2.2) if bead == 0.0 else (2.5, 1.1)
        plucks[bead], _ = ref.synth_pluck(om, amps, f0=F0, dur=dur, decay=dec)
    gap_s, gap_l = np.zeros(int(sr * 0.22)), np.zeros(int(sr * 0.45))
    ref.save_wav(here / "bell.wav", np.concatenate(
        [plucks[0.0], gap_s, plucks[0.0], gap_l, plucks[BEAD], gap_s, plucks[BEAD]]))

    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.2), facecolor="#0f1117")
    colors = ["#60a5fa", "#f472b6", "#34d399"]
    rows = [("Uniform string (bead = 0)", 0.0),
            (f"Centre-loaded string (bead = {BEAD})", BEAD)]
    for r_idx, (label, bead) in enumerate(rows):
        om, xs, modes = out[bead]
        ratios = om / om[0]
        r = ref.rho(xs, bead)
        ax0 = axes[r_idx, 0]
        ax0.fill_between(xs, 0, r, color="#fbbf24", alpha=0.25)
        ax0.plot(xs, r, color="#fbbf24", lw=2.2)
        ax0.set_ylim(0, 2.2)
        ax0.set_title(f"{label}\nmass density ρ(x)", fontsize=10.5)
        ax1 = axes[r_idx, 1]
        ax1.axhline(0, color="#475569", lw=0.8, ls="--")
        for k, (m, col) in enumerate(zip(modes, colors)):
            ax1.plot(xs, m / np.max(np.abs(m)), color=col, lw=2.2,
                     label=f"m{k + 1}: {ratios[k]:.2f}x f1")
        ax1.set_ylim(-1.25, 1.25)
        ax1.set_title("solved eigenmodes", fontsize=10.5)
        ax1.legend(facecolor="#0f1117", edgecolor="#334155",
                   labelcolor="#f0f2f5", fontsize=8.5, loc="lower right")
        ax2 = axes[r_idx, 2]
        freqs = F0 * ratios
        amps = ref.pluck_amps(modes, xs)
        amps = np.array(amps) / max(amps)
        ax2.bar(freqs, amps, width=42, color=colors,
                edgecolor="#f0f2f5", linewidth=0.6)
        for f, a, rt in zip(freqs, amps, ratios):
            ax2.text(f, a + 0.05, f"{rt:.2f}x\n{f:.0f} Hz", ha="center",
                     va="bottom", color="#f0f2f5", fontsize=8.5)
        ax2.set_xlim(120, 900)
        ax2.set_ylim(0, 1.35)
        ax2.set_title(f"pluck spectrum (f1 = {F0:.0f} Hz)", fontsize=10.5)
        ax2.set_xlabel("frequency [Hz]")
        for ax in (ax0, ax1, ax2):
            ax.set_facecolor("#161a24")
            ax.tick_params(colors="#94a3b8")
            ax.title.set_color("#f0f2f5")
            ax.xaxis.label.set_color("#94a3b8")
            for sp in ax.spines.values():
                sp.set_edgecolor("#334155")
    fig.suptitle("the bead-loaded string: the harmonic series stretched into a bell's",
                 color="#f0f2f5", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(here / "bell.png", dpi=150, facecolor=fig.get_facecolor())
    print(f"wrote {here / 'bell.png'} and {here / 'bell.wav'}")


if __name__ == "__main__":
    out = solve()
    check(out)
    if "--no-plot" not in sys.argv:
        draw(out)
