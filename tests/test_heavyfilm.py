"""The heavy soap film's claims, pinned: the catenary between walls in
closed form, the square film against a triangulated one, and the refusal
past the heaviest load."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("jax")

FILES = pathlib.Path(__file__).parent.parent / "examples" / "files"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture(scope="module")
def run():
    """run.py, whose plain `import reference` must find its own neighbour."""
    before = sys.modules.get("reference")
    sys.modules["reference"] = _load("heavyfilm_reference",
                                     FILES / "heavyfilm" / "reference.py")
    try:
        yield _load("heavyfilm_run", FILES / "heavyfilm" / "run.py")
    finally:
        sys.modules.pop("reference")
        if before is not None:
            sys.modules["reference"] = before


def test_between_walls_the_film_is_the_catenary(run):
    du, de = run.between_walls(1.0)
    assert du < 1e-10 and de < 1e-12


def test_the_wall_limit_is_the_catenoids(run):
    catenoid = _load("catenoid_reference", FILES / "catenoid" / "reference.py")
    assert abs(run.reference.strip_limit()[0] - catenoid.existence_limit()) < 1e-6


@pytest.mark.parametrize("load", [0.02, 1.5, 1.9])
def test_the_square_film_matches_the_triangulated_one(run, load):
    w = run.film(load)                             # cold, as shipped
    assert w.certified, w.note
    (U1, k1, *_), (U2, k2, *_) = (run.reference.square_film(run.sag(w), n)
                                  for n in (12, 24))
    assert abs(run.extrapolate(k1, k2) - load) < 2e-4
    U = run.extrapolate(U1, U2[::2, ::2])
    assert np.max(np.abs(U - run.heights(w, 12)[2])) < 2e-4
    if load == 0.02:
        assert abs(run.sag(w) / (run.SAG_PER_LOAD * load) - 1) < 1e-3


def test_past_the_limit_there_is_no_film(run):
    r = run.reference
    limit = run.extrapolate(r.square_limit(12)[0], r.square_limit(24)[0])
    assert abs(limit - 1.992) < 1e-3
    w = run.film(run.TOO_HEAVY)
    assert w.converged is False and not w.certified and w.objective < 0


def test_past_the_turn_the_film_is_not_a_minimum(run):
    r = run.reference
    assert r.softest(*r.square_film(0.28, 12)[:2]) > 0
    assert r.softest(*r.square_film(0.34, 12)[:2]) < 0
