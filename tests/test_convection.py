"""The convection example: the claims on its page that fit in a test."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")
HERE = pathlib.Path(__file__).resolve().parent.parent / "examples" / "files" / "convection"


@pytest.fixture(scope="module")
def ex():
    sys.path.insert(0, str(HERE))
    saved = sys.modules.pop("reference", None)           # other examples have a `reference` too
    try:
        spec = importlib.util.spec_from_file_location("convection_run", HERE / "run.py")
        run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run)
        return run, sys.modules.pop("reference")
    finally:
        sys.path.remove(str(HERE))
        if saved is not None:
            sys.modules["reference"] = saved


def test_the_reference_knows_the_textbook_values(ex):
    _, reference = ex
    for kind, (ra, a) in reference.CRITICAL.items():
        assert abs(reference.onset(a, kind) - ra) < 2e-3, kind
    assert abs(reference.onset(2.0, "free") / reference.free_free(2.0) - 1) < 1e-8


def test_onset_between_solid_plates(ex):
    run, reference = ex
    src = run.setup()["onset"]
    ra_ref, a_ref = reference.CRITICAL["rigid"]
    near = [run.threshold(src, "rigid", a_ref + d) for d in run.NEAR]
    a, ra = run.critical(near, "rigid")
    assert abs(ra - ra_ref) < 2e-3 and abs(a - a_ref) < 2e-3
    assert abs(near[2] / reference.onset(a_ref, "rigid") - 1) < 1e-6      # the collocation solve


def test_onset_with_free_surfaces_is_the_closed_form(ex):
    run, reference = ex
    src = run.setup()["onset"]
    for kind, a in (("free", 2.0), ("half", 3.0)):
        got = run.threshold(src, kind, a)
        assert abs(got / reference.onset(a, kind) - 1) < 1e-6, kind
    assert abs(run.threshold(src, "free", 2.0) / reference.free_free(2.0) - 1) < 1e-6


def test_rolls_carry_the_published_heat(ex):
    run, reference = ex
    out = dict(near={}, wide={}, curve=np.zeros(0), rolls=[])
    start = None
    for ra in (2000, 3000):
        out["rolls"].append(run.roll(run.setup()["rolls"], ra, start))
        start = out["rolls"][-1]["start"]
    for r in out["rolls"]:
        assert r["nu"] > 1.01                                              # not the no-flow state
        assert abs(r["nu"] - reference.flux(r["A"], r["B"], reference.K)) < 2e-4
        assert abs(r["nu"] / reference.NUSSELT[r["ra"]][0] - 1) < 1e-4
    assert out["rolls"][0]["residual"] < 1e-8                              # a root at Ra = 2,000


def test_no_flow_is_refused(ex):
    """The fluid at rest solves the equations too; run.roll must not return
    it. Started exactly there, Newton has nowhere to go."""
    run, _ = ex
    src = run.setup()["rolls"]
    shape = np.asarray(run.roll(src, 2000)["start"]["X"]).shape
    rest = {"X": np.zeros(shape), "Y": np.zeros(shape)}
    with pytest.raises(AssertionError, match="no-flow"):
        run.roll(src, 3000, start=rest, amplitudes=())
