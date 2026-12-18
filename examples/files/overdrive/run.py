"""Solve the op-amp + antiparallel-diode overdrive at three drive levels,
check every waveform against scipy's periodic steady state, measure the
distortion, and render the figure and the listening clip.

    python examples/files/overdrive/run.py          # ~20 s; writes overdrive.png + overdrive.wav
    python examples/files/overdrive/run.py --no-plot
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
_spec = importlib.util.spec_from_file_location("overdrive_reference",
                                               here / "reference.py")
ref = importlib.util.module_from_spec(_spec)
sys.modules["overdrive_reference"] = ref
_spec.loader.exec_module(ref)

BASE = dict(Vin=0.25, Rin=1.0, Rf=10.0, Cf=0.04, A=500.0, Vrail=4.5,
            Is=1e-6, nVt=0.048)
LEVELS = (0.04, 0.25, 0.50)

def _pin_base():
    p = sel.Program((here / "overdrive.sel").read_text())
    for k, v in BASE.items():       # the program's constants are the
        assert float(p.eval(k)) == v, k    # reference's too -- one source

TS = np.linspace(0.0, 1.0, 400, endpoint=False)


def solve():
    _pin_base()
    out = {}
    src = (here / "overdrive.sel").read_text()
    for vin in LEVELS:
        P = dict(BASE, Vin=vin)
        t0 = time.time()
        w = sel.Program(src).edit(Vin=f"Vin = {vin}").run("overdrive")
        assert w.converged and w.violation < 1e-8, f"Vin={vin}: {w.note}"
        u = np.asarray(w.fn("u")(TS))
        print(f"Vin={vin:.2f} V: residual {float(w.objective):.2e}, "
              f"converged   ({time.time() - t0:.1f} s)")
        out[vin] = (u, P)
    return out


def check(out):
    for vin, (u, P) in out.items():
        u_ref = ref.steady_state(P, TS)
        gap = np.max(np.abs(u - u_ref))
        assert gap < 1e-3, (vin, gap)      # scipy's own steady state
    # the clean level is linear, and its gain is not -Rf/Rin: at the
    # fundamental the feedback capacitor shunts Rf, so the closed form is
    # |Zf|/Rin = (Rf / sqrt(1 + (2 pi Rf Cf)^2)) / Rin = 3.697, which the
    # solved waveform reproduces to 1% with essentially no distortion
    u, P = out[0.04]
    _, _, vout, _, _ = ref.circuit(P, u, TS)
    gain = np.max(np.abs(vout)) / P["Vin"]
    rc_gain = (P["Rf"] / np.sqrt(1 + (2 * np.pi * P["Rf"] * P["Cf"]) ** 2)) / P["Rin"]
    assert abs(gain / rc_gain - 1.0) < 0.01, (gain, rc_gain)
    _, _, thd_clean = ref.harmonics(vout)
    assert thd_clean < 0.1, thd_clean
    # the driven levels distort as measured: THD rises with drive and the
    # clipper is symmetric, so odd harmonics dominate even ones
    thds = {}
    for vin in (0.25, 0.50):
        u, P = out[vin]
        _, _, vout, _, _ = ref.circuit(P, u, TS)
        orders, db, thd = ref.harmonics(vout)
        thds[vin] = thd
        assert db[2] > db[1] + 20 and db[4] > db[3] + 20, (vin, db)
    assert 8.5 < thds[0.25] < 10.5, thds
    assert 16.0 < thds[0.50] < 19.0, thds
    assert thds[0.50] > thds[0.25]
    # the clip plays what the solve found: the note's spectrum peaks at
    # 220 Hz, and the overdriven note carries a 660 Hz third harmonic the
    # clean one lacks
    u, P = out[0.50]
    _, _, vout, _, _ = ref.circuit(P, u, TS)
    y = ref.synth_note(vout)
    mag = np.abs(np.fft.rfft(y))
    freqs = np.fft.rfftfreq(len(y), 1 / 44100)
    assert abs(freqs[np.argmax(mag)] - 220.0) < 2.0
    third = mag[np.argmin(np.abs(freqs - 660.0))]
    assert third > 0.02 * mag.max()
    print(f"check: scipy steady state matched at all three levels, clean "
          f"gain on the RC closed form -3.70x, THD {thds[0.25]:.1f}% -> "
          f"{thds[0.50]:.1f}%, odd harmonics dominate, the note plays at 220 Hz")


def draw(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sigs = {}
    for vin, (u, P) in out.items():
        sigs[vin] = ref.circuit(P, u, TS) + (P,)

    _, _, vout_mid, _, _, _ = sigs[0.25]
    _, _, vout_hot, _, _, _ = sigs[0.50]
    orders, db_mid, thd_mid = ref.harmonics(vout_mid)
    _, db_hot, thd_hot = ref.harmonics(vout_hot)

    sr = 44100
    gap = np.zeros(int(sr * 0.28))
    vin_hot = sigs[0.50][0]
    ref.save_wav(here / "overdrive.wav", np.concatenate(
        [ref.synth_note(vin_hot), gap,
         ref.synth_note(vout_mid), gap, ref.synth_note(vout_hot)]))

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.6), facecolor="#0f1117")
    for ax in axes.flat:
        ax.set_facecolor("#161a24")
        ax.tick_params(colors="#94a3b8")
        ax.grid(color="#252c3d", lw=0.7, alpha=0.8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")

    ax = axes[0, 0]
    vin_mid = sigs[0.25][0]
    ax.plot(TS, -3.697 * vin_mid, color="#64748b", ls="--", lw=1.4,
            label="linear RC gain (-3.7x, 0.25 V)")
    ax.plot(TS, sigs[0.04][2], color="#60a5fa", lw=1.8, alpha=0.85,
            label="Vin = 0.04 V (clean)")
    ax.plot(TS, vout_mid, color="#fbbf24", lw=2.4,
            label=f"Vin = 0.25 V (overdrive, THD {thd_mid:.1f}%)")
    ax.plot(TS, vout_hot, color="#f472b6", lw=2.2,
            label=f"Vin = 0.50 V (heavy clip, THD {thd_hot:.1f}%)")
    ax.set_title("soft-clipped output waveforms", color="#f0f2f5",
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("cycle t", color="#94a3b8")
    ax.set_ylabel("v_out (V)", color="#94a3b8")
    ax.legend(facecolor="#0f1117", edgecolor="#334155",
              labelcolor="#f0f2f5", fontsize=8.3, loc="upper right")

    ax = axes[0, 1]
    vm_hot, iD_hot = sigs[0.50][1], sigs[0.50][4]
    ax.plot(TS, vm_hot * 1000.0, color="#34d399", lw=2.2,
            label="v-(t), the virtual ground (mV)")
    ax.set_ylabel("v- (mV)", color="#34d399")
    ax.set_xlabel("cycle t", color="#94a3b8")
    ax.set_title("virtual-ground error and diode conduction (0.50 V)",
                 color="#f0f2f5", fontsize=11, fontweight="bold")
    ax_r = ax.twinx()
    ax_r.plot(TS, iD_hot, color="#f472b6", lw=2.0, alpha=0.9,
              label="i_D(t), the diode pair (mA)")
    ax_r.set_ylabel("i_D (mA)", color="#f472b6")
    ax_r.tick_params(colors="#f472b6")
    ax_r.spines["right"].set_edgecolor("#f472b6")
    lines = ax.get_lines() + ax_r.get_lines()
    ax.legend(lines, [l.get_label() for l in lines], facecolor="#0f1117",
              edgecolor="#334155", labelcolor="#f0f2f5", fontsize=8.5,
              loc="upper right")

    ax = axes[1, 0]
    vin_hot_t = sigs[0.50][0]
    ax.plot(vin_hot_t, -3.697 * vin_hot_t, color="#64748b", ls="--", lw=1.3,
            label="linear RC gain -3.7")
    ax.plot(vin_mid, vout_mid, color="#fbbf24", lw=2.3,
            label="0.25 V loop (Cf phase lag)")
    ax.plot(vin_hot_t, vout_hot, color="#f472b6", lw=2.2,
            label="0.50 V loop (Shockley knee)")
    ax.set_title("dynamic transfer curve, with Cf hysteresis",
                 color="#f0f2f5", fontsize=11, fontweight="bold")
    ax.set_xlabel("v_in (V)", color="#94a3b8")
    ax.set_ylabel("v_out (V)", color="#94a3b8")
    ax.legend(facecolor="#0f1117", edgecolor="#334155",
              labelcolor="#f0f2f5", fontsize=8.5, loc="upper right")

    ax = axes[1, 1]
    w_bar = 0.36
    ax.bar(orders - w_bar / 2, db_mid + 60, width=w_bar, bottom=-60,
           color="#fbbf24", edgecolor="#0f1117",
           label=f"0.25 V (THD {thd_mid:.1f}%)")
    ax.bar(orders + w_bar / 2, db_hot + 60, width=w_bar, bottom=-60,
           color="#f472b6", edgecolor="#0f1117",
           label=f"0.50 V (THD {thd_hot:.1f}%)")
    ax.set_xticks(orders)
    ax.set_ylim(-60, 4)
    ax.set_title("harmonic spectrum: the odd orders of a symmetric clipper",
                 color="#f0f2f5", fontsize=11, fontweight="bold")
    ax.set_xlabel("harmonic order", color="#94a3b8")
    ax.set_ylabel("dB vs f1", color="#94a3b8")
    ax.legend(facecolor="#0f1117", edgecolor="#334155",
              labelcolor="#f0f2f5", fontsize=8.5, loc="upper right")

    fig.suptitle("the op-amp diode soft-clipper, solved whole as one cycle",
                 color="#f0f2f5", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(here / "overdrive.png", dpi=150,
                facecolor=fig.get_facecolor())
    print(f"wrote {here / 'overdrive.png'} and {here / 'overdrive.wav'}")


if __name__ == "__main__":
    out = solve()
    check(out)
    if "--no-plot" not in sys.argv:
        draw(out)
