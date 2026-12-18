"""Transmission lines four ways: the coax's Z0 as two argmins, the lossy
telegrapher steady state as one selection, single-stub matching walked on
an actual Smith chart, and broadband matching pressed against Fano's wall.

    python examples/files/tline/run.py           # ~30 s; writes tline.png
    python examples/files/tline/run.py --no-plot
"""
import argparse
import pathlib

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent


def solve():
    coax = (here / "coax.sel").read_text()
    prog_c = sel.Program(coax)
    assert float(prog_c.eval("a")) == reference.A_IN
    assert float(prog_c.eval("b")) == reference.B_OUT
    w_c = prog_c.run("cw")
    w_l = prog_c.run("lw")
    w_line = sel.Program((here / "line.sel").read_text(),
                         data=dict(om=reference.OM, R=reference.R,
                                   L=reference.L, G=reference.G,
                                   C=reference.C, l=reference.LEN,
                                   Rl=reference.ZLOAD.real,
                                   Xl=reference.ZLOAD.imag)).run("line")
    GL = reference.gamma_load()
    d_star, ls_star = reference.stub_solutions()[0]
    w_m = sel.Program((here / "match.sel").read_text(),
                      data=dict(gr=GL.real, gi=GL.imag,
                                d0=round(d_star, 2),
                                l0=round(ls_star, 2))).run("match")
    w_f = sel.Program((here / "fano.sel").read_text(),
                      data=dict(om=reference.BAND, c=reference.CLOAD)).run("fano")
    for w in (w_c, w_l, w_line, w_m, w_f):
        print(w)
    return w_c, w_l, w_line, w_m, w_f


def check(w_c, w_l, w_line, w_m, w_f):
    gap = {}
    # -- coax: C and L each from their own argmin, against the log formulas
    C_sel = 2 * float(w_c.objective)
    L_sel = 1 / (2 * float(w_l.objective))
    C_ref, L_ref = reference.coax_closed_forms()
    gap["coax C vs ln(b/a)"] = abs(C_sel - C_ref)
    gap["coax L vs ln(b/a)"] = abs(L_sel - L_ref)
    gap["TEM duality LC = mu eps"] = abs(C_sel * L_sel - 1.0)
    z0 = np.sqrt(L_sel / C_sel)
    # -- lossy line: input impedance against the tanh transformation
    I0 = complex(float(w_line["ir"](0.0)), float(w_line["ii"](0.0)))
    gap["Z_in vs tanh formula"] = abs(1.0 / I0 - reference.line_zin())
    zs = np.linspace(0.0, reference.LEN, 101)
    V_ref, _ = reference.line_profile(zs)
    V_sel = np.array([complex(float(w_line["vr"](z)), float(w_line["vi"](z)))
                      for z in zs])
    gap["|V(z)| profile"] = float(np.abs(V_sel - V_ref).max())
    # -- stub match: an exact match, on the Smith chart's own solution
    d_star, ls_star = reference.stub_solutions()[0]
    d_sel = float(w_m["d"]) % np.pi
    ls_sel = float(w_m["ls"]) % np.pi
    gap["stub |Gamma| after match"] = float(np.sqrt(w_m.objective))
    gap["stub (d, ls) vs chart"] = max(abs(d_sel - d_star),
                                       abs(ls_sel - ls_star))
    # -- Fano: the sel minimax equals the independent multi-start solve,
    #    respects the rigorous floor, and spends within the integral budget
    s_sel = float(w_f["s"])
    s_ref, _ = reference.minimax_reference()
    gap["minimax vs Nelder-Mead"] = abs(s_sel - s_ref)
    Gm = reference.ladder_gamma(float(w_f["L1"]), float(w_f["C2"]),
                                float(w_f["L3"]))
    worst = float(Gm.max())
    floor = reference.fano_floor()
    integral = float(np.trapezoid(np.log(1 / Gm), reference.BAND))
    tol = {"coax C vs ln(b/a)": 1e-7, "coax L vs ln(b/a)": 1e-9,
           "TEM duality LC = mu eps": 1e-8, "Z_in vs tanh formula": 1e-9,
           "|V(z)| profile": 1e-8, "stub |Gamma| after match": 1e-10,
           "stub (d, ls) vs chart": 1e-9, "minimax vs Nelder-Mead": 1e-5}
    for k, g in gap.items():
        print(f"{k:<28}{g:.1e}")
        assert g < tol[k], (k, g)
    assert worst >= floor                      # Fano's wall, rigorously
    assert integral <= reference.fano_budget() # within the total budget
    for w in (w_c, w_l, w_line, w_m, w_f):
        assert w.converged
    bare = float(reference.ladder_gamma(0.0, 0.0, 0.0).max())
    print(f"Z0 = {z0:.6f} ({z0 * reference.ETA0:.1f} ohm in vacuum); "
          f"worst-band |Gamma| {bare:.3f} bare -> {worst:.3f} matched, "
          f"Fano floor {floor:.3f}, integral {integral:.3f} <= "
          f"{reference.fano_budget():.3f}")
    return z0, worst, floor


def draw(w_c, w_line, w_m, w_f):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 4, figsize=(17, 4.0))
    a0, a1, a2, a3 = axes

    # coax cross-section: equipotentials of the solved field
    th = np.linspace(0, 2 * np.pi, 200)
    rs = np.linspace(reference.A_IN, reference.B_OUT, 120)
    phi = np.array([float(w_c["f"](r)) for r in rs])
    Rg, Tg = np.meshgrid(rs, th)
    cs = a0.contourf(Rg * np.cos(Tg), Rg * np.sin(Tg),
                     np.tile(phi, (len(th), 1)), levels=20, cmap="viridis")
    a0.add_patch(plt.Circle((0, 0), reference.A_IN, color="w", zorder=3))
    a0.set_aspect("equal")
    a0.set_title("coax potential (argmin field)")
    a0.set_xticks([]); a0.set_yticks([])
    fig.colorbar(cs, ax=a0, fraction=0.046)

    # standing wave
    zs = np.linspace(0.0, reference.LEN, 200)
    V_sel = np.array([complex(float(w_line["vr"](z)), float(w_line["vi"](z)))
                      for z in zs])
    V_ref, _ = reference.line_profile(zs)
    a1.plot(zs, np.abs(V_sel), lw=2, label="|V(z)| (selection)")
    a1.plot(zs, np.abs(V_ref), "k--", lw=1, label="two-wave closed form")
    a1.set_xlabel("z"); a1.set_title("lossy line standing wave")
    a1.legend(frameon=False, fontsize=8)

    # the Smith chart, with the matching walk
    a2.add_patch(plt.Circle((0, 0), 1, fill=False, color="0.6", lw=1.2))
    for r in (0.2, 0.5, 1.0, 2.0, 5.0):
        a2.add_patch(plt.Circle((r / (1 + r), 0), 1 / (1 + r), fill=False,
                                color="0.85", lw=0.7))
    for x in (0.2, 0.5, 1.0, 2.0):
        for sx in (x, -x):
            c = plt.Circle((1, 1 / sx), 1 / abs(sx), fill=False,
                           color="0.9", lw=0.6)
            c.set_clip_path(plt.Circle((0, 0), 1, transform=a2.transData))
            a2.add_patch(c)
    GL = reference.gamma_load()
    d_sel = float(w_m["d"]) % np.pi
    ts = np.linspace(0, d_sel, 100)
    walk1 = GL * np.exp(-2j * ts)
    y1 = reference.y_toward_generator(d_sel)
    bs = np.linspace(0, -y1.imag, 100)
    ys = y1 + 1j * bs
    walk2 = (1 - ys) / (1 + ys)
    a2.plot(walk1.real, walk1.imag, lw=2, color="#d62728",
            label="rotate: line length d")
    a2.plot(walk2.real, walk2.imag, lw=2, color="#1f77b4",
            label="stub: add susceptance")
    a2.plot(GL.real, GL.imag, "o", color="#d62728", ms=6)
    a2.plot(0, 0, "*", color="k", ms=12, zorder=5)
    a2.set_xlim(-1.08, 1.08); a2.set_ylim(-1.08, 1.08)
    a2.set_aspect("equal"); a2.set_xticks([]); a2.set_yticks([])
    a2.set_title("single-stub match, to the center")
    a2.legend(frameon=False, fontsize=8, loc="lower left")

    # Fano
    om = reference.BAND
    a3.plot(om, reference.ladder_gamma(0.0, 0.0, 0.0), color="0.6",
            label="bare RC load")
    a3.plot(om, reference.ladder_gamma(float(w_f["L1"]), float(w_f["C2"]),
                                       float(w_f["L3"])),
            lw=2, color="#d62728", label="minimax-matched")
    a3.axhline(reference.fano_floor(), color="k", ls="--", lw=1,
               label="Fano floor (no network beats this)")
    a3.set_xlabel("omega"); a3.set_ylabel("|Gamma|")
    a3.set_ylim(0, 1)
    a3.set_title("broadband match vs Fano's wall")
    a3.legend(frameon=False, fontsize=8)

    for a in (a1, a3):
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = here / "tline.png"
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()
    w_c, w_l, w_line, w_m, w_f = solve()
    check(w_c, w_l, w_line, w_m, w_f)
    if not args.no_plot:
        draw(w_c, w_line, w_m, w_f)
