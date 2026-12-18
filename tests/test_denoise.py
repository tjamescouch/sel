"""The denoising family's checks, compact: Tikhonov and Laplacian against
their exact 2D DCT-II closed forms, the nonlinear three against an
independent NumPy/SciPy L-BFGS-B solve, and the structural signature that
motivates L1 fidelity -- impulse outliers barely touch it."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "denoise"
_spec = importlib.util.spec_from_file_location("denoise_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


@pytest.fixture(scope="module")
def solved():
    # the program prepares its own data; the references read the SAME
    # image and operators back out of it (one phantom, two solvers)
    prog = sel.Program((here / "denoise.sel").read_text())
    clean = np.asarray(prog.eval("clean"))
    noisy = np.asarray(prog.eval("y"))
    imp_mask = np.asarray(prog.eval("imp")) > 0.5
    data = dict(reference.PARAMS, N=48,
                D=np.asarray(prog.eval("D")), DT=np.asarray(prog.eval("DT")),
                L=np.asarray(prog.eval("L")), y=noisy)
    ws = {name: prog.run(name)
          for name in ("tikhonov", "laplacian", "tv", "huber_tv", "l1_tv")}
    assert all(w.converged for w in ws.values())
    return clean, noisy, imp_mask, data, ws


def test_quadratic_denoisers_match_dct_closed_forms(solved):
    _, noisy, _, data, ws = solved
    tik = reference.tikhonov_exact(noisy, data["lam_h1"])
    lap = reference.laplacian_exact(noisy, data["lam_h2"])
    assert float(np.max(np.abs(np.asarray(ws["tikhonov"]["u"]) - tik))) < 1e-6
    assert float(np.max(np.abs(np.asarray(ws["laplacian"]["u"]) - lap))) < 1e-6


def test_nonlinear_denoisers_match_scipy(solved):
    _, noisy, _, data, ws = solved
    for name in ("tv", "huber_tv", "l1_tv"):
        u_ref, fun_ref = reference.scipy_denoise(
            name, noisy, data["D"], data["DT"], eps=data["eps"], delta=data["delta"],
            lam_tv=data["lam_tv"], lam_l1=data["lam_l1"])
        assert abs(float(ws[name].objective) - fun_ref) < 1e-4
        assert float(np.max(np.abs(np.asarray(ws[name]["u"]) - u_ref))) < 5e-3


def test_l1_fidelity_shrugs_off_impulses(solved):
    clean, _, imp_mask, _, ws = solved
    err = {k: float(np.mean(np.abs(np.asarray(ws[k]["u"])[imp_mask] - clean[imp_mask])))
           for k in ("tv", "l1_tv")}
    assert err["l1_tv"] < 0.5 * err["tv"]
