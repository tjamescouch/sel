"""examples/tline: transmission lines four ways. The coax's C and L each
from their own argmin against the log closed forms (and their product on
the TEM duality LC = mu eps); the lossy telegrapher steady state against
the tanh impedance transformation and the exact two-wave profile; the
single-stub argmin landing on the Smith chart's closed-form solution with
|Gamma| = 0; and the broadband minimax agreeing with an independent
multi-start Nelder-Mead while respecting Fano's rigorous floor."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "tline"
_spec = importlib.util.spec_from_file_location("tline_reference",
                                               here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


def test_coax_constants_are_two_argmins():
    prog = sel.Program((here / "coax.sel").read_text(),
                       data=dict(a=reference.A_IN, b=reference.B_OUT))
    w_c = prog.run("cw")
    w_l = prog.run("lw")
    assert w_c.converged and w_l.converged
    C_sel = 2 * float(w_c.objective)
    L_sel = 1 / (2 * float(w_l.objective))
    C_ref, L_ref = reference.coax_closed_forms()
    assert abs(C_sel - C_ref) < 1e-7
    assert abs(L_sel - L_ref) < 1e-9
    assert abs(C_sel * L_sel - 1.0) < 1e-8          # LC = mu eps (TEM)


def test_lossy_line_matches_tanh_transformation():
    w = sel.Program((here / "line.sel").read_text(),
                    data=dict(om=reference.OM, R=reference.R, L=reference.L,
                              G=reference.G, C=reference.C, l=reference.LEN,
                              Rl=reference.ZLOAD.real,
                              Xl=reference.ZLOAD.imag)).run("line")
    assert w.converged
    I0 = complex(float(w["ir"](0.0)), float(w["ii"](0.0)))
    assert abs(1.0 / I0 - reference.line_zin()) < 1e-9
    zs = np.linspace(0.0, reference.LEN, 51)
    V_ref, _ = reference.line_profile(zs)
    V_sel = np.array([complex(float(w["vr"](z)), float(w["vi"](z)))
                      for z in zs])
    assert float(np.abs(V_sel - V_ref).max()) < 1e-8


def test_stub_match_lands_on_the_smith_chart():
    GL = reference.gamma_load()
    d_star, ls_star = reference.stub_solutions()[0]
    w = sel.Program((here / "match.sel").read_text(),
                    data=dict(gr=GL.real, gi=GL.imag,
                              d0=round(d_star, 2),
                              l0=round(ls_star, 2))).run("match")
    assert w.converged
    assert float(np.sqrt(w.objective)) < 1e-10       # an exact match
    assert abs(float(w["d"]) % np.pi - d_star) < 1e-9
    assert abs(float(w["ls"]) % np.pi - ls_star) < 1e-9


def test_fano_minimax_and_wall():
    w = sel.Program((here / "fano.sel").read_text(),
                    data=dict(om=reference.BAND, c=reference.CLOAD)).run("fano")
    assert w.converged
    s_sel = float(w["s"])
    s_ref, _ = reference.minimax_reference(starts=25)
    assert abs(s_sel - s_ref) < 1e-5
    Gm = reference.ladder_gamma(float(w["L1"]), float(w["C2"]),
                                float(w["L3"]))
    assert float(Gm.max()) >= reference.fano_floor()
    integral = float(np.trapezoid(np.log(1 / Gm), reference.BAND))
    assert integral <= reference.fano_budget()
    # matching genuinely helps: the bare load's worst case is far worse
    assert float(Gm.max()) < 0.75 * float(reference.ladder_gamma(0, 0, 0).max())
