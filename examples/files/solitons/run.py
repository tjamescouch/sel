"""Solve four field-theory solitons, check their energies against exact
values (and the Skyrmion against a scipy boundary-value solve), check the
profiles, and draw them (solitons.png).

    python examples/files/solitons/run.py          # writes solitons.png
    python examples/files/solitons/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
NAMES = ("kink", "vortex", "monopole", "skyrmion")


def solve():
    p = sel.load(here / "solitons.sel")
    wits = {}
    for name in NAMES:
        t0 = time.time()
        w = p.run(name)
        assert w.converged, f"{name}: {w.note}"
        wits[name] = w
        print(f"{name:9s} E = {float(w.objective):.10f}   ({time.time() - t0:.1f} s)")
    return wits


def profiles(wits, n=400):
    """The physical fields, rebuilt from the solved unknowns."""
    def grid(X):
        return np.linspace(0.01, X, n)

    def at(name, var, x):
        return np.asarray(wits[name][var](x))

    x = grid(10.0)
    out = {"kink": (x, x / 10 + x * (10 - x) * at("kink", "v", x))}
    r = grid(14.0)
    f = r / 14 + r * (14 - r) * at("vortex", "g", r)
    a = (r / 14) ** 2 + r**2 * (14 - r) * at("vortex", "h", r)
    out["vortex"] = (r, f, a)
    H = r * at("monopole", "p", r)
    K = (1 - (r / 14) ** 2) * (1 + r**2 * at("monopole", "k", r))
    out["monopole"] = (r, H, K)
    s = grid(20.0)
    out["skyrmion"] = (s, np.pi / (1 + s**2) + s * at("skyrmion", "q", s))
    return out


def check(wits, prof):
    E = {k: float(w.objective) for k, w in wits.items()}
    exact = {"kink": reference.KINK, "vortex": reference.VORTEX,
             "monopole": reference.MONOPOLE}
    for name, e in exact.items():
        rel = E[name] / e - 1
        print(f"{name:9s} relative energy error {rel:+.1e}")
        # a trial field can only sit above a Bogomolny bound
        assert -1e-10 < rel < 5e-9, (name, rel)
    sk = reference.skyrmion_energy()
    print(f"skyrmion  scipy gives {sk:.10f}, difference {E['skyrmion'] - sk:+.1e}")
    assert abs(E["skyrmion"] - sk) < 1e-7

    x, phi = prof["kink"]
    ek = np.abs(phi - reference.kink_profile(x)).max()
    r, H, K = prof["monopole"]
    Hx, Kx = reference.monopole_profiles(r)
    em = max(np.abs(H - Hx).max(), np.abs(K - Kx).max())
    # the vortex has no closed form, but at critical coupling it obeys
    # first-order equations the program never mentions: B = (1 - f^2) / 2
    r, f, a = prof["vortex"]
    B = np.gradient(a, r, edge_order=2) / r
    ev = np.abs(B - (1 - f**2) / 2)[5:-5].max()
    print(f"profile errors: kink {ek:.1e}, monopole {em:.1e}; "
          f"vortex |B - (1 - f^2)/2| {ev:.1e} (finite differences)")
    assert ek < 1e-5 and em < 2e-4 and ev < 1e-3, (ek, em, ev)
    return E


def draw(prof, E):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange = "#2a6f97", "#e07a1f"
    fig, ax = plt.subplots(2, 2, figsize=(9.6, 6.8), dpi=160)

    x, phi = prof["kink"]
    ax[0, 0].plot(np.r_[-x[::-1], x], np.r_[-phi[::-1], phi], color=blue)
    ax[0, 0].set(xlim=(-6, 6), xlabel="x", ylabel="field",
                 title=f"Kink: E = {E['kink']:.8f}\nexact 2√2/3")

    r, f, a = prof["vortex"]
    B = np.gradient(a, r, edge_order=2) / r
    ax[0, 1].plot(r, f, color=blue, label="Higgs field f")
    ax[0, 1].plot(r, B, color=orange, label="magnetic field B")
    ax[0, 1].set(xlim=(0, 8), xlabel="distance from the core",
                 title=f"Higgs vortex: E = {E['vortex']:.8f}\nexact π")
    ax[0, 1].legend(frameon=False)

    r, H, K = prof["monopole"]
    ax[1, 0].plot(r, H, color=blue, label="Higgs field H")
    ax[1, 0].plot(r, K, color=orange, label="gauge field K")
    ax[1, 0].set(xlim=(0, 14), ylim=(0, 1.02), xlabel="distance from the centre",
                 title=f"BPS monopole: E = {E['monopole']:.7f}\nexact 4π")
    ax[1, 0].legend(frameon=False)

    s, F = prof["skyrmion"]
    ax[1, 1].plot(s, F, color=blue)
    ax[1, 1].set(xlim=(0, 8), ylim=(0, 3.3), xlabel="distance from the centre",
                 ylabel="profile F",
                 title=f"Skyrmion: E = {E['skyrmion']:.7f} × 12π²\nmatches a scipy solve")
    for q in ax.flat:
        q.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(here / "solitons.png", bbox_inches="tight")
    print(f"wrote {here / 'solitons.png'}")


if __name__ == "__main__":
    wits = solve()
    prof = profiles(wits)
    E = check(wits, prof)
    if "--no-plot" not in sys.argv:
        draw(prof, E)
