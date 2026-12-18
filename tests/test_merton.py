"""Merton's problem three ways (examples/files/merton): the path-space policy and
the HJB system must both land on the closed form, and on each other."""
import importlib.util
import pathlib

import numpy as np
import pytest

import sel

HERE = pathlib.Path(__file__).parent.parent / "examples" / "files" / "merton"

spec = importlib.util.spec_from_file_location("merton_reference", HERE / "reference.py")
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)


def test_closed_form_f_matches_its_ode():
    g = reference.f_ode()
    ts = np.linspace(0, 1, 11)
    assert np.max(np.abs(reference.f(ts) - g(ts))) < 1e-8


def test_paths_learn_the_merton_policy():
    T = 16
    tv = np.arange(T + 1) / T
    w = sel.Program((HERE / "policy.sel").read_text(),
                    data=dict(T=T, zs=np.zeros(T), tv=tv,
                              dw=np.exp(-reference.RHO * tv))).run("act")
    assert w.converged

    p, q = w["p"], w["q"]
    pi = lambda t, l: np.asarray(p(np.full_like(np.asarray(l, float), t), np.tanh(l)))
    cr = lambda t, l: np.exp(np.asarray(q(np.full_like(np.asarray(l, float), t), np.tanh(l))))

    # on fresh paths of the same discrete market, the learned policy matches
    # the closed-form policy's value (and may beat it: it plays the discrete game)
    regret = reference.J(reference.closed_pi, reference.closed_cr, T) - reference.J(pi, cr, T)
    assert -1e-2 < regret < 1e-3, regret

    # and the policy itself is Merton's, on the region the paths visit
    lw = reference.paths(reference.closed_pi, reference.closed_cr, T)
    for s in range(T):
        band = np.quantile(lw[:, s], [0.1, 0.5, 0.9])
        assert np.abs(pi(s / T, band) - reference.pi_star()).max() < 0.25
        assert np.abs(cr(s / T, band) * reference.f(s / T) - 1).max() < 0.05


def test_hjb_system_rediscovers_the_closed_form():
    prog = sel.Program((HERE / "hjb.sel").read_text())
    h0 = np.zeros((6, 6))
    h0[0, 0] = np.exp(-reference.RHO)          # start at the terminal condition
    w1 = prog.run("hjb", start={"h": h0, "pc": np.zeros((4, 4)), "qc": np.zeros((6, 6))})
    w = prog.run("hjb", via="newton disc h: cheb(6, 6) disc pc: cheb(4, 4) "
                            "disc qc: cheb(6, 6) quad 20",
                 start={k: w1[k].coefficients for k in ("h", "pc", "qc")})
    assert w.converged and float(w.objective) < 1e-8

    tt, xx = np.meshgrid(np.linspace(0, 1, 9), np.linspace(-0.6, 0.6, 7))
    h_ref = np.exp(-reference.RHO * tt) * reference.f(tt) ** 2
    h_hat = np.asarray(w["h"](tt.ravel(), xx.ravel())).reshape(tt.shape)
    pi_hat = np.asarray(w["pc"](tt.ravel(), xx.ravel())).reshape(tt.shape)
    cr_hat = np.exp(np.asarray(w["qc"](tt.ravel(), xx.ravel())).reshape(tt.shape))
    assert np.abs(h_hat / h_ref - 1).max() < 1e-3
    assert np.abs(pi_hat - reference.pi_star()).max() < 1e-3
    assert np.abs(cr_hat * reference.f(tt) - 1).max() < 1e-3
