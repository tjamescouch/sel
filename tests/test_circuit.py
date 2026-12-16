"""examples/circuit: four routes into SPICE territory, each a selection.
The tests run all four at example scale (the whole example takes ~10 s)
and hold each to its independent reference: the ladder to the nodal solve
and the continued fraction, the bridge to Kirchhoff assembled directly --
including scipy's Newton genuinely failing from the poor start -- the
rectifier to stiff Radau integration, and the tunnel diode to its
load-line roots and to the ODE's history-dependence."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "circuit"
_spec = importlib.util.spec_from_file_location("circuit_reference",
                                               here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


def test_ladder_minimum_heat_is_kirchhoff():
    n = 8
    B, g, I = reference.ladder_network(n)
    w = sel.Program((here / "ladder.sel").read_text(),
                    data=dict(B=B, g=g, I=I, m=len(g), nf=n)).run("op")
    assert w.converged
    v = np.asarray(w["v"])
    assert np.max(np.abs(v - reference.nodal_solve(B, g, I))) < 1e-9
    assert abs(v[0] - reference.ladder_reff(n)) < 1e-9


def test_bridge_cocontent_argmin_solves_kcl():
    Br, sr, gr, Bd, sd = reference.bridge_network()
    w = sel.Program((here / "bridge.sel").read_text(),
                    data=dict(Br=Br, sr=sr, gr=gr, Bd=Bd, sd=sd,
                              mr=len(gr), md=len(sd), nf=3,
                              isat=reference.ISAT, vt=reference.VT)).run("bridge")
    assert w.converged
    v = np.asarray(w["v"])
    assert np.max(np.abs(reference.bridge_kcl(v))) < 1e-8
    v_good, ok = reference.bridge_newton([4.6, 4.0, 0.6])
    assert ok and np.max(np.abs(v - v_good)) < 1e-7
    # the folklore, pinned: plain Newton on KCL fails from this start,
    # while the convex co-content argmin cannot fail
    _, ok_bad = reference.bridge_newton([4.0, 2.0, 0.5])
    assert not ok_bad


def test_rectifier_transient_matches_radau():
    w = sel.Program((here / "rectifier.sel").read_text(),
                    data=dict(C=reference.C_F, R=reference.R_LOAD,
                              Vm=reference.VM, isat=reference.ISAT_R,
                              vt=reference.VT_R, T=reference.T_END)).run("tran")
    assert w.converged and float(w.objective) < 1e-3
    ts = np.linspace(0, reference.T_END, 801)
    v_sel = ts * np.asarray(w["h"](ts))
    assert np.max(np.abs(v_sel - reference.rectifier_ivp(ts))) < 5e-3


def test_tunnel_diode_selection_vs_history():
    roots = reference.tunnel_roots()
    assert len(roots) == 3
    src = (here / "tunnel.sel").read_text()
    lo = float(sel.Program(src, data=dict(Vb=reference.VB, Rb=reference.RB,
                                          v0=0.1)).run("tunnel")["v"])
    hi = float(sel.Program(src, data=dict(Vb=reference.VB, Rb=reference.RB,
                                          v0=1.1)).run("tunnel")["v"])
    assert abs(lo - roots[0]) < 1e-8 and abs(hi - roots[2]) < 1e-8
    # the deep well is the high state, but the cold-start ODE parks low:
    # selection is not simulation once the device remembers
    assert reference.tunnel_cocontent(hi) < reference.tunnel_cocontent(lo)
    assert abs(reference.tunnel_settle(0.0) - roots[0]) < 1e-6
    assert abs(reference.tunnel_settle(1.2) - roots[2]) < 1e-6
