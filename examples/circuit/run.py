"""Circuits as selections: four routes into SPICE territory. A linear
network's operating point is Maxwell's minimum-heat argmin; a diode
bridge's is the argmin of its convex co-content (with a certificate, where
Newton-on-KCL from a poor start genuinely fails); a rectifier's whole
transient is one function-unknown least squares; and a tunnel diode marks
the honest boundary, where bistability makes selection and simulation
part ways.

    python examples/circuit/run.py        # ~10 s; writes circuit.png
"""
import argparse
import pathlib

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent
N_LADDER = 8


def solve():
    B, g, I = reference.ladder_network(N_LADDER)
    w_op = sel.Program((here / "ladder.sel").read_text(),
                       data=dict(B=B, g=g, I=I, m=len(g), nf=N_LADDER)).run("op")
    Br, sr, gr, Bd, sd = reference.bridge_network()
    w_br = sel.Program((here / "bridge.sel").read_text(),
                       data=dict(Br=Br, sr=sr, gr=gr, Bd=Bd, sd=sd,
                                 mr=len(gr), md=len(sd), nf=3,
                                 isat=reference.ISAT, vt=reference.VT)).run("bridge")
    w_tr = sel.Program((here / "rectifier.sel").read_text(),
                       data=dict(C=reference.C_F, R=reference.R_LOAD,
                                 Vm=reference.VM, isat=reference.ISAT_R,
                                 vt=reference.VT_R, T=reference.T_END)).run("tran")
    tunnel = (here / "tunnel.sel").read_text()
    w_lo = sel.Program(tunnel, data=dict(Vb=reference.VB, Rb=reference.RB,
                                         v0=0.1)).run("tunnel")
    w_hi = sel.Program(tunnel, data=dict(Vb=reference.VB, Rb=reference.RB,
                                         v0=1.1)).run("tunnel")
    return w_op, w_br, w_tr, w_lo, w_hi


def check(w_op, w_br, w_tr, w_lo, w_hi):
    # -- ladder: argmin == nodal solve == continued fraction
    B, g, I = reference.ladder_network(N_LADDER)
    v = np.asarray(w_op["v"])
    gap = np.max(np.abs(v - reference.nodal_solve(B, g, I)))
    reff = reference.ladder_reff(N_LADDER)
    print(f"ladder: minimum heat vs nodal solve {gap:.1e}; "
          f"R_eff {v[0]:.10f} vs continued fraction {reff:.10f} "
          f"(infinite ladder: {(np.sqrt(5) - 1) / 2:.6f})")
    assert w_op.converged and gap < 1e-9 and abs(v[0] - reff) < 1e-9

    # -- bridge: the argmin satisfies KCL; Newton-on-KCL needs a good start
    vb = np.asarray(w_br["v"])
    kcl = np.max(np.abs(reference.bridge_kcl(vb)))
    print(f"bridge: nodes (a, p, q) = {np.round(vb, 4)}, |KCL| = {kcl:.1e}, "
          f"out = {vb[1] - vb[2]:.4f} V")
    assert w_br.converged and kcl < 1e-8
    v_good, ok_good = reference.bridge_newton([4.6, 4.0, 0.6])
    v_bad, ok_bad = reference.bridge_newton([4.0, 2.0, 0.5])
    assert ok_good and np.max(np.abs(vb - v_good)) < 1e-7
    print(f"  scipy Newton from a nearby start agrees to "
          f"{np.max(np.abs(vb - v_good)):.1e}; from (4, 2, 0.5) it "
          + ("converged" if ok_bad else "FAILS -- the convex argmin cannot"))
    assert not ok_bad      # the folklore, reproduced: this start defeats fsolve

    # -- rectifier: the one-shot transient against stiff Radau integration
    ts = np.linspace(0, reference.T_END, 801)
    v_sel = ts * np.asarray(w_tr["h"](ts))
    v_ref = reference.rectifier_ivp(ts)
    gap = np.max(np.abs(v_sel - v_ref))
    print(f"rectifier: whole-trajectory argmin vs Radau {gap:.1e} "
          f"(ripple {v_ref[ts > 1].min():.3f}..{v_ref.max():.3f} V)")
    assert w_tr.converged and float(w_tr.objective) < 1e-3 and gap < 5e-3

    # -- tunnel: two wells; the ODE picks by history, the argmin by depth
    roots = reference.tunnel_roots()
    lo, hi = float(w_lo["v"]), float(w_hi["v"])
    assert len(roots) == 3
    assert abs(lo - roots[0]) < 1e-8 and abs(hi - roots[2]) < 1e-8
    assert abs(reference.tunnel_settle(0.0) - roots[0]) < 1e-6
    assert abs(reference.tunnel_settle(1.2) - roots[2]) < 1e-6
    co = reference.tunnel_cocontent(np.array([lo, hi]))
    deep = hi if co[1] < co[0] else lo
    print(f"tunnel: wells at v = {lo:.4f} and {hi:.4f}, co-content "
          f"{co[0]:.5f} vs {co[1]:.5f} -- the minimum-heat state is "
          f"v = {deep:.4f}, but a cold start settles at "
          f"{reference.tunnel_settle(0.0):.4f}")
    assert co[1] < co[0]   # at Vb = 1.02 the deep well is the high state
    return v, vb, (ts, v_sel, v_ref)


def draw(v_ladder, v_bridge, tran, w_lo, w_hi):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11.6, 8.0), dpi=120,
                           layout="constrained")
    fig.suptitle('circuits as selections:  "op = @[v] 0.5 sum(g (B v)^2) - '
                 'sum(I v)"  and kin', fontsize=11)

    # ladder
    a = ax[0, 0]
    ks = np.arange(1, 13)
    a.plot(ks, [reference.ladder_reff(k) for k in ks], "o-", color="#457b9d",
           ms=4, lw=1.2, label="continued fraction")
    a.plot([N_LADDER], [v_ladder[0]], "*", color="#e76f51", ms=14,
           label="minimum-heat argmin")
    a.axhline((np.sqrt(5) - 1) / 2, color="0.6", lw=0.9, ls="--",
              label=r"$(\sqrt{5}-1)/2$")
    a.set_xlabel("ladder sections"); a.set_ylabel(r"$R_\mathrm{eff}$  [$\Omega$]")
    a.legend(fontsize=8, frameon=False)
    a.set_title("Maxwell 1873: dissipated heat is minimal\nexactly at Kirchhoff's solution",
                fontsize=10)

    # bridge
    a = ax[0, 1]
    dv = np.linspace(-5.2, 0.45, 400)
    a.semilogy(dv, np.maximum(reference.diode_i(dv), 1e-13), color="#2a9d8f", lw=1.6)
    Br, sr, gr, Bd, sd = reference.bridge_network()
    dvs = Bd @ v_bridge + sd
    a.semilogy(dvs, np.maximum(reference.diode_i(dvs), 1e-13), "o",
               color="#e76f51", ms=7)
    for d, lbl in ((dvs[0], "D1, D4 conduct"), (dvs[1], "D2, D3 blocked")):
        a.annotate(lbl, (d, max(float(reference.diode_i(d)), 1e-13)),
                   textcoords="offset points", xytext=(-12, 10), fontsize=8)
    a.set_ylim(1e-13, 1)
    a.set_xlabel("diode voltage  [V]"); a.set_ylabel("diode current  [A]")
    a.set_title("the bridge's four diodes on Shockley's law:\n"
                "co-content argmin = KCL root, certificate included", fontsize=10)

    # rectifier
    a = ax[1, 0]
    ts, v_sel, v_ref = tran
    a.plot(ts, reference.VM * np.sin(2 * np.pi * ts), color="0.8", lw=1.0,
           label=r"source $v_s(t)$")
    a.plot(ts, v_sel, color="#457b9d", lw=1.8, label="SEL: one argmin")
    a.plot(ts, v_ref, color="#e76f51", lw=1.2, ls="--", label="scipy Radau")
    a.set_xlabel("t  [s]"); a.set_ylabel("v  [V]")
    a.legend(fontsize=8, frameon=False, loc="lower right")
    a.set_title("SPICE's .TRAN as a single selection:\n"
                "the whole waveform is one function unknown", fontsize=10)

    # tunnel
    a = ax[1, 1]
    vv = np.linspace(-0.05, 1.08, 400)
    a.plot(vv, reference.tunnel_cocontent(vv), color="#2a9d8f", lw=1.6)
    lo, hi = float(w_lo["v"]), float(w_hi["v"])
    for x, lbl, dy in ((lo, "cold start parks here", 14),
                       (hi, "minimum heat lives here", 14)):
        a.plot([x], [reference.tunnel_cocontent(x)], "o", color="#e76f51", ms=7)
        a.annotate(lbl, (x, float(reference.tunnel_cocontent(x))),
                   textcoords="offset points", xytext=(-30, dy), fontsize=8)
    a.set_xlabel("v  [V]"); a.set_ylabel("co-content")
    a.set_title("the honest boundary: a tunnel diode is bistable --\n"
                "selection picks depth, the circuit picks history", fontsize=10)

    fig.savefig(here / "circuit.png")
    print("wrote circuit.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--no-plot", action="store_true")
    o = p.parse_args()
    w_op, w_br, w_tr, w_lo, w_hi = solve()
    v, vb, tran = check(w_op, w_br, w_tr, w_lo, w_hi)
    if not o.no_plot:
        draw(v, vb, tran, w_lo, w_hi)
