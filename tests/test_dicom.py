"""examples/files/dicom: the ct program, unchanged, on a real DICOM slice. The
slice is virtually re-scanned (no inverse crime: the sinogram comes from
sub-sampled line integrals of the full-resolution image, not the projector
being inverted) and each route is held to the same NumPy/SciPy references
as the ct example, resized to this grid. Small grid here for speed; the
example's defaults (64x64, 90 views) run in examples/files/dicom/run.py."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")
pytest.importorskip("pydicom")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "dicom"


def load(name):
    import sys
    spec = importlib.util.spec_from_file_location(f"dicom_{name}", here / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(here))        # run.py does "import reference"
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(here))
    return mod


run = load("run")
reference = load("reference")

import sel  # noqa: E402


@pytest.fixture(scope="module")
def solved():
    # size 48 (detector T = 71, the ct example's own size): reference.fbp's
    # odd-lag mask needs integer fftfreq values, and at some other sizes
    # (e.g. 32, where M = 196) numpy returns 97.000...03 and the mask goes
    # empty -- a latent rounding issue in ct/reference.py, reported upstream
    d, truth, hu = run.setup(run.get_testdata_file("CT_small.dcm"), 48, 60, 2e4)
    prog = sel.Program((here.parent / "ct" / "ct.sel").read_text(), data=d)
    wit = {k: prog.run(k) for k in ("ridge", "tvct")}
    out = {"fbp": np.asarray(prog["fbp"])}
    out.update({k: np.asarray(w["x"]) for k, w in wit.items()})
    return d, wit, out, truth, hu


def test_fbp_matches_fft_ramp_filter(solved):
    d, _, out, _, _ = solved
    A = reference.projector(d)
    assert np.max(np.abs(out["fbp"] - reference.fbp(d, A))) < 1e-10


def test_ridge_matches_normal_equations(solved):
    d, wit, out, _, _ = solved
    assert wit["ridge"].converged
    A = reference.projector(d)
    assert np.max(np.abs(out["ridge"] - reference.ridge(d, A))) < 1e-10


def test_tv_matches_scipy(solved):
    d, wit, out, _, _ = solved
    A = reference.projector(d)
    x, fun = reference.tv(d, A)
    assert np.max(np.abs(out["tvct"] - x)) < 1e-3
    assert abs(wit["tvct"].objective - fun) < 1e-5


def test_tv_beats_the_other_routes(solved):
    # the penalties are tuned for the example's 64x64 default, where the full
    # ordering TV < ridge < FBP also holds and run.py's check asserts it; off
    # the tuned size the ridge weight is not calibrated, but TV still wins
    _, _, out, truth, hu = solved
    rmse = {k: float(np.sqrt(np.mean((hu(v) - truth) ** 2))) for k, v in out.items()}
    assert rmse["tvct"] < min(rmse["fbp"], rmse["ridge"])
