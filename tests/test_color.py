"""The color example's check, compact: the smoothest-metamer spectrum for
one target matches the closed-form QP solve in the example's reference.py
(shape, smoothness energy, and the three tristimulus integrals), and stays
strictly inside [0, 1], which is what licenses that closed form."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "color"
_spec = importlib.util.spec_from_file_location("color_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402

TS = np.linspace(0.0, 1.0, 401)


def test_coral_spectrum_is_the_smoothest_metamer():
    target = reference.TARGETS["coral"]
    Xt, Yt, Zt = target
    w = sel.Program((here / "upsample.sel").read_text(),
                    data=dict(Xt=Xt, Yt=Yt, Zt=Zt)).run("upsample")
    assert w.converged and w.violation < 1e-6
    R = np.array([float(w["R"](t)) for t in TS])
    assert np.abs(reference.xyz(TS, R) - np.array(target)).max() < 1e-5
    assert 0.0 < R.min() and R.max() < 1.0
    R_ref, obj_ref = reference.upsample(np.array(target))
    assert np.abs(R - np.interp(TS, reference.T, R_ref)).max() < 2e-3
    assert abs(w.objective - obj_ref) / obj_ref < 1e-3
