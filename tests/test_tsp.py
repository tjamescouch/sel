"""examples/files/tsp: the travelling salesman by annealed elastic net. The
relaxation is not exact, so the tests pin what run.py measures: a known
instance it solves to the brute-force optimum, a known instance it misses
(the honesty half), and that every ring it produces reads off a valid tour.
Small instances here; the example's 40-city run is examples/files/tsp/run.py."""
import importlib.util
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "tsp"


def load(name):
    spec = importlib.util.spec_from_file_location(f"tsp_{name}", here / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(here))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(here))
    return mod


run = load("run")
reference = load("reference")


def net_tour(seed):
    C = reference.make_cities(run.SMALL, seed)
    y, _ = run.anneal(C, int(2.5 * run.SMALL))
    order, distinct = reference.read_tour(C, y)
    assert distinct == run.SMALL           # a valid tour: every city its own point
    return reference.tour_length(C, order), reference.exact(C)[0]


def test_a_hit_the_net_finds_a_brute_force_optimum():
    L, best = net_tour(seed=2)
    assert L == pytest.approx(best, abs=1e-9)


def test_a_miss_the_relaxation_is_not_exact():
    # seed 4 is the batch's worst case: the net converges to a tour about 20%
    # longer than the optimum -- the reason no caption may claim optimality
    L, best = net_tour(seed=4)
    assert L > best * 1.05
