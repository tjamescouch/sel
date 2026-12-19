"""The raytrace and teapot examples: every claim on their pages, held to the
independent renderer beside each one."""
import importlib.util
import pathlib
import sys

import numpy as np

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


def test_raytrace_soft_picture_gives_back_all_seven_numbers():
    run = _example("raytrace")
    d = run.reference.rays(32)
    run.check_soft(*run.solve(run.reference.picture(run.TRUE, d), d))


def test_raytrace_hard_picture_cannot_give_the_distance():
    run = _example("raytrace")
    d = run.reference.rays(32)
    _, got = run.solve(run.reference.picture(run.TRUE, d, "hard"), d)
    run.check_hard(got, d)
    # the soft edge is what tells the two balls apart
    twin = run.reference.farther(run.TRUE, 2)
    assert np.abs(run.reference.picture(twin, d) - run.reference.picture(run.TRUE, d)).max() > 0.01


def test_raytrace_a_start_that_misses_is_certified_and_wrong():
    run = _example("raytrace")
    d = run.reference.rays(32)
    start = {**run.START, "cx": -0.6, "cy": -0.6, "r": 0.3}
    w, got = run.solve(run.reference.picture(run.TRUE, d), d, start)
    assert w.converged and w.objective > 1 and abs(got["cy"] - run.TRUE["cy"]) > 1


def test_teapot_lands_where_brute_force_does():
    run = _example("teapot")
    run.check(run.setup(160, 120), 160, 120)


def test_teapot_picture_is_a_picture():
    run = _example("teapot")
    img = run.read(run.setup(80, 60), "red", "green", "blue")
    assert np.isfinite(img).all() and img.min() >= 0 and img.max() <= 1 and np.ptp(img) > 0.3
