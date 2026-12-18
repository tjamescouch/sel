"""examples/files/ct: computed tomography — Beer-Lambert, the Radon transform,
filtered backprojection and the argmin that replaces it. Every route is held
to an independent NumPy/SciPy reference, and the sinogram comes from the
closed-form ellipse line integrals, not the projector being inverted."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "ct"
_spec = importlib.util.spec_from_file_location("ct_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402


@pytest.fixture(scope="module")
def solved():
    d = reference.make_data()
    prog = sel.Program((here / "ct.sel").read_text(), data=d)
    wit = {k: prog.run(k) for k in ("ridge", "tvct")}
    out = {k: np.asarray(prog[k]) for k in ("blur", "fbp")}
    out.update({k: np.asarray(w["x"]) for k, w in wit.items()})
    return d, prog, wit, out


def test_projector_matches_sparse_numpy_build(solved):
    d, prog, _, _ = solved
    A = reference.projector(d)
    assert np.max(np.abs(np.asarray(prog["A"]).reshape(A.shape) - A)) < 1e-10


def test_fbp_matches_fft_ramp_filter(solved):
    d, _, _, out = solved
    A = reference.projector(d)
    assert np.max(np.abs(out["fbp"] - reference.fbp(d, A))) < 1e-10


def test_ridge_matches_the_normal_equations(solved):
    d, _, wit, out = solved
    assert wit["ridge"].converged
    A = reference.projector(d)
    assert np.max(np.abs(out["ridge"] - reference.ridge(d, A))) < 1e-10


def test_tv_matches_scipy_lbfgsb(solved):
    d, _, wit, out = solved
    assert wit["tvct"].converged
    A = reference.projector(d)
    x, fun = reference.tv(d, A)
    assert np.max(np.abs(out["tvct"] - x)) < 1e-5
    assert abs(wit["tvct"].objective - fun) < 1e-5


def test_tv_beats_fbp_and_ridge_on_rmse(solved):
    _, _, _, out = solved
    truth = reference.phantom()
    rmse = {k: float(np.sqrt(np.mean((out[k] - truth) ** 2)))
            for k in ("fbp", "ridge", "tvct")}
    assert rmse["tvct"] < 0.7 * min(rmse["fbp"], rmse["ridge"])
