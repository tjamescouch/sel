"""Sweep the ring separation H across the Goldschmidt exchange and the
existence limit, warm-starting each solve from the last (the outer
continuation is the algorithm; each stage is one smooth selection). Check
the converged films against the closed-form catenoid, and check that past
the limit the witness refuses the aliased number AND names the quadrature.

    python examples/files/catenoid/run.py          # about 60 s; writes catenoid.png
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
SRC = (here / "catenoid.sel").read_text()
SWEEP = [0.60, 0.80, 1.00, 1.06, 1.15, 1.25, 1.31]
BROKEN = [1.35, 1.50]
TS = np.linspace(-1.0, 1.0, 400)


def profile(w):
    v = w["v"]
    vs = np.array([float(v(t)) for t in TS])
    return np.exp(-np.logaddexp(0.0, vs) * (1.0 - TS ** 2))


# ---------------------------------------------------------------- solve

def solve():
    rows, start = [], None
    t0 = time.time()
    for H in SWEEP:
        p = sel.Program(SRC).edit(H=f"H = {H}")
        w = p.run("catenoid", start=start)
        assert w.converged, f"H={H} did not converge"
        start = {"v": np.asarray(w["v"].coefficients)}
        rows.append(dict(H=H, area=float(w.objective), rs=profile(w)))
        print(f"H={H:.2f}: area={rows[-1]['area']:.4f}  "
              f"r_neck={rows[-1]['rs'][200]:.4f}")
    broken = []
    for H in BROKEN:
        w = sel.Program(SRC).edit(H=f"H = {H}").run("catenoid")
        broken.append(dict(H=H, area=float(w.objective), conv=w.converged,
                           note=w.note or ""))
        print(f"H={H:.2f}: area={broken[-1]['area']:.4f}  "
              f"conv={broken[-1]['conv']}")
    print(f"[{time.time() - t0:.1f} s for the sweep]")
    return rows, broken


# ---------------------------------------------------------------- check

def check(rows, broken):
    # the closed-form landmarks themselves
    H_c = reference.existence_limit()
    H_g = reference.goldschmidt_exchange()
    print(f"existence limit H_c = {H_c:.4f}, Goldschmidt exchange "
          f"H_g = {H_g:.4f}")
    assert abs(H_c - 1.3255) < 1e-3
    assert abs(H_g - 1.0554) < 1e-3

    for r in rows:
        # every converged film is the closed-form catenoid
        A = reference.area_exact(r["H"])
        assert abs(r["area"] - A) < 1e-4, (r["H"], r["area"], A)
        gap = float(np.max(np.abs(r["rs"] - reference.profile_exact(r["H"], TS))))
        assert gap < 1e-3, (r["H"], gap)
        # and sits on the right side of the Goldschmidt exchange
        assert (r["area"] > reference.TWO_DISKS) == (r["H"] > H_g)

    for b in broken:
        # past the limit: no lie, and the reason is named
        assert not b["conv"], b["H"]
        assert b["area"] < reference.TWO_DISKS       # the aliased number...
        assert "under-resolved" in b["note"], b["H"]  # ...is explained
    print("all checks passed")


# ---------------------------------------------------------------- draw

def draw(rows, broken):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    H_c = reference.existence_limit()
    H_g = reference.goldschmidt_exchange()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    Hs = np.linspace(0.3, H_c - 1e-6, 200)
    ax1.plot(Hs, [reference.area_exact(h) for h in Hs], color="0.6", lw=1.2,
             label="closed-form catenoid area")
    ax1.axhline(reference.TWO_DISKS, color="tab:orange", ls="--", lw=1.2,
                label="two flat disks, $2\\pi$")
    ax1.axvline(H_g, color="tab:green", ls=":", lw=1.2,
                label=f"equal area, $H_g$ = {H_g:.4f}")
    ax1.axvline(H_c, color="tab:red", ls="--", lw=1.2,
                label=f"existence limit, $H_c$ = {H_c:.4f}")
    ax1.plot([r["H"] for r in rows], [r["area"] for r in rows], "o",
             color="tab:blue", label="SEL, continuation in H")
    ax1.plot([b["H"] for b in broken], [b["area"] for b in broken], "x",
             color="tab:red", ms=9, mew=2.5,
             label="refused: NOT converged,\nintegral under-resolved")
    ax1.set_xlabel("ring separation $H$"); ax1.set_ylabel("area")
    ax1.set_title("the film, the disks, and the honest refusal")
    ax1.legend(fontsize=7.5, loc="upper left")

    for r in rows:
        if r["H"] in (0.60, 1.00, 1.25, 1.31):
            zs = TS * r["H"] / 2.0
            ax2.plot(r["rs"], zs, lw=2, label=f"H = {r['H']:.2f}")
            ax2.plot(-r["rs"], zs, lw=2, color=ax2.lines[-1].get_color())
    ax2.set_xlabel("$r$"); ax2.set_ylabel("$z$")
    ax2.set_title("cross-sections, necking toward pinch-off")
    ax2.set_aspect("equal"); ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(here / "catenoid.png", dpi=150)
    print(f"wrote {here / 'catenoid.png'}")


if __name__ == "__main__":
    rows, broken = solve()
    check(rows, broken)
    if "--no-plot" not in sys.argv:
        draw(rows, broken)
