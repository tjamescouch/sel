"""Solve the plain gate and the Schmitt trigger on the same noisy ramp
(the trigger staged from the plain solution), check both against scipy,
measure the chatter and the hysteresis thresholds, and draw the figure.

    python examples/files/schmitt/run.py            # ~15 s; writes schmitt.png
    python examples/files/schmitt/run.py --no-plot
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
_spec = importlib.util.spec_from_file_location("schmitt_reference",
                                               here / "reference.py")
ref = importlib.util.module_from_spec(_spec)
sys.modules["schmitt_reference"] = ref
_spec.loader.exec_module(ref)

PARAMS = dict(Vdd=3.3, Vref=1.65, G=9.0, tau=0.014, beta_s=0.22)
TS = np.linspace(0.0, 1.0, 2001)


def solve():
    p = sel.Program((here / "schmitt.sel").read_text())
    for k, v in PARAMS.items():     # the reference integration must see
        assert float(p.eval(k)) == v    # the same circuit the program does
    out = {}
    t0 = time.time()
    w = p.run("plain")
    assert w.converged, w.note
    out["plain"] = PARAMS["Vdd"] + TS * np.asarray(w.fn("h")(TS))
    print(f"plain:   residual {float(w.objective):.2e}, converged "
          f"({time.time() - t0:.1f} s)")
    # the bistable trigger from a cold start falls into a wrong-switch-time
    # local minimum; the memoryless gate already knows roughly when things
    # happen, so its solution seeds the trigger
    t0 = time.time()
    w2 = p.run("schmitt", start={"h": np.asarray(w.values["h"].coefficients)})
    assert w2.converged, w2.note
    out["schmitt"] = PARAMS["Vdd"] + TS * np.asarray(w2.fn("h")(TS))
    print(f"schmitt: residual {float(w2.objective):.2e}, converged, "
          f"staged from the plain solve ({time.time() - t0:.1f} s)")
    return out


def check(out):
    beta = PARAMS["beta_s"]
    vt_hi = (1 - beta) * PARAMS["Vref"] + beta * PARAMS["Vdd"]
    vt_lo = (1 - beta) * PARAMS["Vref"]
    for name, beta_v in (("plain", 0.0), ("schmitt", beta)):
        v_ref = ref.integrate(PARAMS, beta_v, TS)
        gap = np.max(np.abs(out[name] - v_ref))
        assert gap < 0.05, (name, gap)       # scipy, rtol 1e-10
    # the story, measured: the plain gate's transitions carry volts of
    # extra travel, the trigger's carry none
    for lo, hi in ((0.1, 0.45), (0.55, 0.9)):
        assert ref.excess_travel(TS, out["plain"], lo, hi) > 1.5
        assert ref.excess_travel(TS, out["schmitt"], lo, hi) < 0.05
    # the trigger switches where its own thresholds say: the input at the
    # mid-rail crossings sits on VT+ (falling output) and VT- (rising),
    # within the noise it rode in on
    sw = ref.switch_times(TS, out["schmitt"], PARAMS["Vdd"])
    assert len(sw) == 2
    vin_at = ref.vin_parts(sw)[0]
    assert abs(vin_at[0] - vt_hi) < 0.15, (vin_at[0], vt_hi)
    assert abs(vin_at[1] - vt_lo) < 0.15, (vin_at[1], vt_lo)
    # the plain gate has one threshold: both crossings happen near Vref
    swp = ref.switch_times(TS, out["plain"], PARAMS["Vdd"])
    vin_p = ref.vin_parts(swp)[0]
    assert np.all(np.abs(vin_p - PARAMS["Vref"]) < 0.3)
    print(f"check: scipy matched for both gates, plain excess travel "
          f">1.5 V per edge vs <0.05 V for the trigger, switches at "
          f"VT+ = {vt_hi:.2f} V and VT- = {vt_lo:.2f} V")


def draw(out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    vin, _ = ref.vin_parts(TS)
    v_plain, v_schmitt = out["plain"], out["schmitt"]
    Vref, beta = PARAMS["Vref"], PARAMS["beta_s"]
    vt_hi = (1 - beta) * Vref + beta * PARAMS["Vdd"]
    vt_lo = (1 - beta) * Vref

    fig = plt.figure(figsize=(12.6, 7.2), facecolor="#0f1117")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0])

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(TS, vin, color="#94a3b8", lw=1.2, alpha=0.85,
             label="noisy input v_in(t)")
    ax1.axhline(Vref, color="#64748b", ls=":", lw=1.0,
                label=f"plain threshold Vref = {Vref:.2f} V")
    ax1.plot(TS, v_plain, color="#f472b6", lw=2.0, label="plain NOT gate")
    ax1.plot(TS, v_schmitt, color="#34d399", lw=2.3,
             label="Schmitt trigger")
    ax1.set_title("one slow noisy ramp, two gates", color="#f0f2f5",
                  fontsize=11.5, fontweight="bold")
    ax1.set_ylabel("V", color="#94a3b8")
    ax1.set_ylim(-0.3, 3.7)
    ax1.legend(facecolor="#0f1117", edgecolor="#334155",
               labelcolor="#f0f2f5", fontsize=8.3, loc="lower center", ncol=2)

    ax2 = fig.add_subplot(gs[1, 0])
    mask = (TS >= 0.14) & (TS <= 0.42)
    ax2.axhspan(vt_lo, vt_hi, color="#34d399", alpha=0.10,
                label=f"hysteresis band [{vt_lo:.2f}, {vt_hi:.2f}] V")
    ax2.axhline(Vref, color="#f472b6", ls=":", lw=1.1, alpha=0.8)
    ax2.axhline(vt_hi, color="#34d399", ls="--", lw=1.1, alpha=0.8)
    ax2.plot(TS[mask], vin[mask], color="#94a3b8", lw=1.5,
             label="v_in crossing noise")
    ax2.plot(TS[mask], v_plain[mask], color="#f472b6", lw=2.4,
             label="plain NOT: chatter")
    ax2.plot(TS[mask], v_schmitt[mask], color="#34d399", lw=2.6,
             label="Schmitt: one snap")
    ax2.set_title("the rising transition, zoomed", color="#f0f2f5",
                  fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("cycle t", color="#94a3b8")
    ax2.set_ylabel("V", color="#94a3b8")
    ax2.set_ylim(-0.3, 3.7)
    ax2.legend(facecolor="#0f1117", edgecolor="#334155",
               labelcolor="#f0f2f5", fontsize=8.3, loc="upper right")

    ax3 = fig.add_subplot(gs[:, 1])
    ax3.plot(vin, v_plain, color="#f472b6", lw=1.8, alpha=0.85,
             label="plain NOT: one knife-edge")
    ax3.plot(vin, v_schmitt, color="#34d399", lw=2.5,
             label="Schmitt: hysteresis loop")
    ax3.axvline(vt_lo, color="#34d399", ls="--", lw=1.0, alpha=0.65)
    ax3.axvline(vt_hi, color="#34d399", ls="--", lw=1.0, alpha=0.65)
    ax3.text(vt_lo - 0.05, 0.25, f"VT-\n{vt_lo:.2f} V", color="#34d399",
             ha="right", fontsize=8.8)
    ax3.text(vt_hi + 0.05, 2.85, f"VT+\n{vt_hi:.2f} V", color="#34d399",
             ha="left", fontsize=8.8)
    ax3.set_title("dynamic transfer curve:\npositive feedback opens the loop",
                  color="#f0f2f5", fontsize=11.5, fontweight="bold")
    ax3.set_xlabel("v_in (V)", color="#94a3b8")
    ax3.set_ylabel("v_out (V)", color="#94a3b8")
    ax3.set_ylim(-0.3, 3.7)
    ax3.legend(facecolor="#0f1117", edgecolor="#334155",
               labelcolor="#f0f2f5", fontsize=9.0, loc="lower left")

    for ax in (ax1, ax2, ax3):
        ax.set_facecolor("#161a24")
        ax.tick_params(colors="#94a3b8")
        ax.grid(color="#252c3d", lw=0.7, alpha=0.8)
        for sp in ax.spines.values():
            sp.set_edgecolor("#334155")

    fig.suptitle("why a plain NOT gate bounces on a slow edge, "
                 "and how positive feedback fixes it",
                 color="#f0f2f5", fontsize=13.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(here / "schmitt.png", dpi=150,
                facecolor=fig.get_facecolor())
    print(f"wrote {here / 'schmitt.png'}")


if __name__ == "__main__":
    out = solve()
    check(out)
    if "--no-plot" not in sys.argv:
        draw(out)
