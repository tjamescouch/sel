"""Recover the 120 kVp spectrum at two smoothing weights and check both
sides of the identifiability story: the beam-quality numbers (half-value
layers, mean energy) agree with the truth at either weight, while the
recovered K-line share swings by a factor of five -- the transmission
data fits inside the noise either way, so it does not measure the lines.

    python examples/files/xray/run.py          # ~30 s; writes xray.png
    python examples/files/xray/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
LAM_LO, LAM_HI = 30.0, 10000.0


def solve():
    z = np.load(here / "xray.npz")
    base = dict(Ev=z["E"], kram=z["kram"], lines=z["lines"],
                KA=z["KA"], KC=z["KC"], mA=z["m_al"], mC=z["m_cu"],
                sg=float(z["sigma"]), K=int(z["E"].size))
    src = (here / "xray.sel").read_text()
    out = {}
    for lam in (LAM_LO, LAM_HI):
        t0 = time.time()
        # a stall is pressed (warm re-run, then a 2% lam nudge), never
        # excused: the checks below stand as written
        p = sel.Program(src, data=dict(base, lam=lam))
        w = p.run("fit")
        for _ in range(2):
            if w.converged and w.certified:
                break
            w = p.run("fit", start={"p": w["p"], "b": w["b"]})
        for bump in (1.02, 0.98):
            if w.converged and w.certified:
                break
            p2 = sel.Program(src, data=dict(base, lam=lam * bump))
            w = p2.run("fit", start={"p": w["p"], "b": w["b"]})
        assert w.converged and w.certified, f"lam={lam}: {w.note}"
        sp = np.asarray(w["p"]) ** 2 * z["kram"] + float(w["b"]) ** 2 * z["lines"]
        sl = float(w["b"]) ** 2 * z["lines"]
        pa, pc = z["KA"] @ sp, z["KC"] @ sp
        res = np.concatenate([(pa / pa[0] - z["m_al"]) / z["m_al"],
                              (pc / pc[0] - z["m_cu"]) / z["m_cu"]])
        out[lam] = dict(spec=sp, lines=sl, rms=float(np.sqrt(np.mean(res ** 2))),
                        worst=float(np.max(np.abs(res)) / float(z["sigma"])),
                        pa=pa / pa[0], pc=pc / pc[0])
        print(f"lam={lam}: rms misfit {out[lam]['rms']:.4%} "
              f"(noise {float(z['sigma']):.1%})   ({time.time() - t0:.0f} s)")
    return z, out


def check(z, out):
    E, W_Q = z["E"], z["W_Q"]
    summaries = {}
    for lam, r in out.items():
        s = r["spec"]
        summaries[lam] = dict(
            hvl1=reference.hvl(E, W_Q, s, "al", 1),
            hvl2=reference.hvl(E, W_Q, s, "al", 2),
            mean=reference.mean_energy(E, W_Q, s),
            share=reference.line_share(E, W_Q, s, r["lines"]),
        )
        # both fits sit inside the noise...
        assert r["rms"] < float(z["sigma"])          # rms inside the noise
        assert r["worst"] < 2.0                       # and no reading past 2 sigma
        # ...and both recover the beam-quality numbers
        assert abs(summaries[lam]["hvl1"] - z["truth_hvl1"]) / z["truth_hvl1"] < 0.005
        assert abs(summaries[lam]["hvl2"] - z["truth_hvl2"]) / z["truth_hvl2"] < 0.01
        assert abs(summaries[lam]["mean"] - z["truth_mean"]) / z["truth_mean"] < 0.005
        print(f"lam={lam}: HVL1 {summaries[lam]['hvl1']:.3f} mm Al "
              f"(true {float(z['truth_hvl1']):.3f}), mean {summaries[lam]['mean']:.2f} keV "
              f"(true {float(z['truth_mean']):.2f}), line share {summaries[lam]['share']:.3f} "
              f"(true {float(z['truth_share']):.3f})")
    # the negative result, as a check: two spectra that both fit the
    # data inside the noise disagree about the lines by > 0.15
    spread = abs(summaries[LAM_LO]["share"] - summaries[LAM_HI]["share"])
    assert spread > 0.15, spread
    print(f"line-share spread across lam: {spread:.3f} -- "
          "the transmission data does not measure the lines")
    return summaries


def draw(z, out, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    E = z["E"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.6, 4.6), dpi=160)
    norm = float(np.sum(E * z["W_Q"] * z["truth"]))
    ax.plot(E, z["truth"] / norm, color="black", lw=1.6, label="truth (generator)")
    for lam, color in ((LAM_LO, "#c1121f"), (LAM_HI, "#2a6f97")):
        s = out[lam]["spec"]
        s = s / float(np.sum(E * z["W_Q"] * s))
        ax.plot(E, s, color=color, lw=1.4,
                label=f"recovered, $\\lambda$ = {lam:g} (line share {summaries[lam]['share']:.2f})")
    ax.set_xlabel("energy  (keV)")
    ax.set_ylabel("spectral density  (per keV, energy-normalised)")
    ax.set_title("Both recoveries fit the data inside the noise;\n"
                 "they disagree about the K lines", fontsize=10.5)
    ax.legend(fontsize=8.5)

    for t, m, fit, color, lab in ((z["t_al"], z["m_al"], out[LAM_LO]["pa"], "#a07d2f", "Al"),
                                  (z["t_cu"], z["m_cu"], out[LAM_LO]["pc"], "#5c4d7d", "Cu")):
        bx.semilogy(t, m, "o", ms=4, color=color, label=f"{lab} data")
        bx.semilogy(t, fit, "-", lw=1.2, color=color, label=f"{lab} fit")
    bx.axhline(0.5, ls=":", color="0.6", lw=1.0)
    bx.annotate(f"HVL$_1$ = {summaries[LAM_LO]['hvl1']:.2f} mm Al "
                f"(true {float(z['truth_hvl1']):.2f})",
                (z["t_al"][-1], 0.53), fontsize=9, ha="right")
    bx.set_xlabel("filter thickness  (mm)")
    bx.set_ylabel("detector signal  (relative)")
    bx.set_title(f"23 transmission readings, {float(z['sigma']):.1%} noise", fontsize=10.5)
    bx.legend(fontsize=8.5)
    fig.suptitle("X-ray spectrometry by attenuation: beam quality is identifiable, the line share is not",
                 y=1.02)
    fig.tight_layout()
    fig.savefig(here / "xray.png", bbox_inches="tight")
    print(f"wrote {here / 'xray.png'}")


if __name__ == "__main__":
    z, out = solve()
    summaries = check(z, out)
    if "--no-plot" not in sys.argv:
        draw(z, out, summaries)
