"""The wells, ring and chirp examples: every claim on their pages, held to
the independent reference beside each one."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("scipy")
FILES = pathlib.Path(__file__).parent.parent / "examples" / "files"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _example(name):
    """run.py, whose plain `import reference` must find its own neighbour."""
    before = sys.modules.get("reference")
    sys.modules["reference"] = _load(f"{name}_reference", FILES / name / "reference.py")
    try:
        return _load(f"{name}_run", FILES / name / "run.py")
    finally:
        sys.modules.pop("reference")
        if before is not None:
            sys.modules["reference"] = before


def test_wells_every_start_is_certified_in_a_real_valley():
    run = _example("wells")
    found = run.reference.valleys()
    assert len(found) == 3
    p = run.setup()
    assert run.check(run.solve(p), found) == 0              # the shipped start: the deepest
    reached = {s: run.check(run.solve(p, s), found) for s in run.STARTS}
    assert sorted(reached.values()).count(0) == 4 and set(reached.values()) == {0, 1, 2}
    near = min(range(3), key=lambda k: np.hypot(found[k][0] + 2, found[k][1] + 2))
    assert reached[(-2.0, -2.0)] != near                    # not the nearest one


def test_wells_the_problem_is_the_surface():
    run = _example("wells")
    pts = np.random.default_rng(0).uniform(-3, 3, (50, 2))
    got = run.solve(run.setup()).problem.objective(pts)
    assert np.allclose(got, run.reference.V(*pts.T), atol=1e-12)


def test_ring_has_every_level():
    run = _example("ring")
    vals, v = run.check(run.solve(run.setup()))
    assert (vals < 0).sum() == 2
    assert np.abs(v).argmax() == 9


def test_chirp_residuals_name_the_missing_mode():
    run = _example("chirp")
    left = run.check(run.solve(run.setup()))
    rms = {k: np.sqrt(np.mean(r ** 2)) for k, r in left.items()}
    assert rms["one"] == pytest.approx(0.167, abs=1e-3)
    assert rms["two"] == pytest.approx(0.028, abs=1e-3)
