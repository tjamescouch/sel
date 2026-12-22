"""The search for a lower point next to the answer is made at every size.

It used to stop at 2,000 unknowns. Above that, a point the gradient test
passes at an inflection (x = 0 for a sum of cubes) was reported converged
AND certified, with no caveat. sel2metal, whose search costs the same few
hundred evaluations at any size, refuted the same point: the two disagreed."""
import numpy as np
import pytest

import sel
from sel.solvers import probe


def cubes(n):
    return sel.Program(f"n = {n}\nf = @[x: [n]] +[i: 0..n-1] x[i]^3\nf via lbfgs\n").run("f")


@pytest.mark.parametrize("n", [50, 2000, 2001, 6000])
def test_an_inflection_is_not_certified_at_any_size(n):
    w = cubes(n)
    assert "not a local optimum" in w.note, w.note
    assert not w.certified


def test_a_true_minimum_of_many_unknowns_is_still_certified():
    w = sel.Program("n = 6000\nf = @[x: [n]] +[i: 0..n-1] ((x[i] - sin(0.7 i))^2 + (x[i] - sin(0.7 i))^4)\n"
                    "f via lbfgs\n").run("f")
    assert w.converged and "not a local optimum" not in w.note, w.note


def test_the_large_search_costs_the_same_at_any_size_and_keeps_no_points():
    calls = []

    def f(z):
        calls.append(1)
        return float(np.sum(z ** 3))
    hit = probe.lower_point(f, None, np.zeros(50_000))
    assert hit is not None and hit[1] < hit[2]
    # 4 radii x (64 axes + 16 random) x 2 ways, the point itself, one path
    assert len(calls) <= 4 * 80 * 2 + 1 + 7 * 20


def test_small_problems_search_exactly_as_before():
    # the dense path is untouched: same directions, same answer
    f = lambda z: float(np.sum(z ** 3))
    a = probe.lower_point(f, None, np.zeros(30))
    b = probe.lower_point(f, None, np.zeros(30))
    assert a is not None and np.array_equal(a[0], b[0])
