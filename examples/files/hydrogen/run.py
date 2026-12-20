"""Solve hydrogen from the radial energy functional, turn the solved pure
numbers into laboratory ones (ionization energy, Lyman-alpha, the 21 cm
line, the polarizability), check each against the measured value, and draw
the atom (hydrogen.png).

    python examples/files/hydrogen/run.py          # ~15 s; writes hydrogen.png
    python examples/files/hydrogen/run.py --no-plot
"""
import pathlib
import sys
import time

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
RM = 30.0


def solve():
    p = sel.load(here / "hydrogen.sel")
    wits = {}
    for name in ("h1s", "h2s", "stark"):
        t0 = time.time()
        w = p.run(name)
        assert w.converged and w.violation < 1e-8, f"{name}: {w.note}"
        wits[name] = w
        print(f"{name}: objective = {w.objective:.10f}   ({time.time() - t0:.1f} s)")
    return p, wits


def u_of(w, var):
    """The radial function u(r) = r R(r) from a solved witness: the unknown
    times the O(1) envelope the program uses, sign-fixed to be positive at
    its largest lobe."""
    fn = w[var]
    rs = np.linspace(0.0, RM, 2001)
    u = rs * (RM - rs) / 225.0 * np.asarray(fn(rs))
    if u[np.argmax(np.abs(u))] < 0:
        u = -u
    return rs, u


def check(wits):
    e1, e2, es = (float(wits[n].objective) for n in ("h1s", "h2s", "stark"))

    # the solved pure numbers against the closed forms
    assert abs(e1 - reference.E_1S) < 1e-8, e1
    assert abs(e2 - reference.E_2S) < 1e-7, e2
    assert abs(es - reference.E_STARK2) < 1e-6, es

    # the density at the proton: R(0) = lim u/r = (4/Rm) w1(0)
    w1 = wits["h1s"]["w1"]
    r0 = (4.0 / RM) * abs(float(np.asarray(w1(0.0))))
    pi_psi0_sq = r0 * r0 / 4.0
    assert abs(pi_psi0_sq - reference.PI_PSI0_SQ) < 1e-7, pi_psi0_sq

    # the laboratory numbers, each a conversion of a solved quantity
    ion = reference.ionization_ev(e1)
    lym = reference.lyman_alpha_nm(e1, e2)
    hf = reference.hyperfine_mhz(pi_psi0_sq, anomalous=True)
    hf2 = reference.hyperfine_mhz(pi_psi0_sq, anomalous=False)
    alpha = -2.0 * es

    print(f"ionization energy   {ion:.4f} eV      (measured {reference.ION_EV_MEASURED:.4f};"
          f" the {reference.ION_EV_MEASURED - ion:.4f} left is relativity + QED)")
    print(f"Lyman-alpha         {lym:.3f} nm    (measured {reference.LYMAN_NM_MEASURED:.3f})")
    print(f"21 cm line          {hf:.1f} MHz    (measured {reference.HF_MHZ_MEASURED:.1f};"
          f" {hf2:.1f} without the electron's anomalous moment)")
    print(f"polarizability      {alpha:.6f} a0^3 = {reference.polarizability_a3(alpha):.4f} A^3"
          f"   (exact: 9/2)")

    assert abs(ion - reference.ION_EV_MEASURED) < 3e-4
    assert abs(lym - reference.LYMAN_NM_MEASURED) < 5e-3
    assert abs(hf - reference.HF_MHZ_MEASURED) < 0.5
    # the anomalous moment moves the line toward the measured value
    assert abs(hf - reference.HF_MHZ_MEASURED) < abs(hf2 - reference.HF_MHZ_MEASURED)
    assert abs(alpha - reference.ALPHA_POL) < 2e-5
    return dict(ion=ion, lym=lym, hf=hf, hf2=hf2, alpha=alpha)


def draw(p, wits, nums):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.2), dpi=160)

    # left: the radial probability densities, peak of 1s at one Bohr radius
    rs, u1 = u_of(wits["h1s"], "w1")
    _, u2 = u_of(wits["h2s"], "w2")
    ax.axvline(1.0, color="0.35", lw=1.0)
    ax.annotate("$a_0$", (1.0, 0.555), ha="center", fontsize=10, color="0.55")
    ax.plot(rs, u1 ** 2, color="#4fb3f0", lw=2.2)
    ax.plot(rs, u2 ** 2, color="#e07a1f", lw=2.2)
    ax.annotate(f"1s   E = {wits['h1s'].objective:.6f}", (2.2, 0.50),
                fontsize=11, color="#4fb3f0")
    ax.annotate(f"2s   E = {wits['h2s'].objective:.6f}", (6.5, 0.21),
                fontsize=11, color="#e07a1f")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 0.58)
    ax.set_xlabel("r  (Bohr radii)")
    ax.set_ylabel("radial probability density")
    ax.set_title("The 1s peak sits at one Bohr radius\n"
                 f"$\\Rightarrow$ {nums['ion']:.4f} eV to ionize,  "
                 f"Lyman-$\\alpha$ {nums['lym']:.3f} nm,  "
                 f"21 cm line {nums['hf']:.1f} MHz")

    # right: the atom polarizing in a field (the solved first-order response)
    g = wits["stark"]["g"]
    n = 361
    xs = np.linspace(-6, 6, n)
    zs = np.linspace(-6, 6, n)
    X, Z = np.meshgrid(xs, zs)
    R = np.sqrt(X ** 2 + Z ** 2) + 1e-9
    w1 = wits["h1s"]["w1"]
    rr = np.linspace(0.0, RM, 4001)
    u1g = rr * (RM - rr) / 225.0 * np.asarray(w1(rr))
    if u1g[np.argmax(np.abs(u1g))] < 0:
        u1g = -u1g
    fg = rr ** 2 * (RM - rr) / 4000.0 * np.asarray(g(rr))
    psi0 = np.interp(R, rr, np.where(rr > 0, u1g / np.maximum(rr, 1e-9), 0.0))
    psi0[R < rr[1]] = u1g[1] / rr[1]
    f_over_r = np.interp(R, rr, np.where(rr > 0, fg / np.maximum(rr, 1e-9), 0.0))
    cos_t = Z / R
    # the response density to first order: dn = 2 psi0 psi1, the dipole lobes
    dn = 2.0 * psi0 * cos_t * f_over_r
    m = np.max(np.abs(dn))
    ax2.contourf(X, Z, dn, levels=np.linspace(-m, m, 25), cmap="berlin")
    ax2.contour(X, Z, psi0 ** 2, levels=6, colors="0.6", linewidths=0.5, alpha=0.7)
    ax2.plot(0, 0, "+", color="w", ms=9, mew=1.8)
    ax2.annotate("", xy=(4.9, 5.3), xytext=(4.9, 2.9),
                 arrowprops=dict(arrowstyle="-|>", color="0.75", lw=1.6))
    ax2.annotate("$\\mathcal{E}$", (5.25, 4.0), fontsize=13, color="0.75")
    ax2.set_aspect("equal")
    ax2.set_xlabel("x  (Bohr radii)")
    ax2.set_ylabel("z")
    ax2.set_title("The response density $2\\psi_0\\psi_1$: charge shifts against the field\n"
                  f"$\\alpha = {nums['alpha']:.5f}\\,a_0^3 = 9/2$ exactly "
                  f"$= {reference.polarizability_a3(nums['alpha']):.3f}$ Å$^3$")

    fig.suptitle("Hydrogen from one functional: solve for the state, read off the experiments",
                 y=1.0)
    fig.tight_layout()
    fig.savefig(here / "hydrogen.png", bbox_inches="tight")
    print(f"wrote {here / 'hydrogen.png'}")


if __name__ == "__main__":
    p, wits = solve()
    nums = check(wits)
    if "--no-plot" not in sys.argv:
        draw(p, wits, nums)
