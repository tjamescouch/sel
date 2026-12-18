"""via eigen: ground states as generalized eigenproblems -- the global
discrete optimum with no start and no gradient bar, honest refusals for
every shape it cannot take, and the degeneracy of the basis surfaced
instead of hidden."""
import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402
from sel.values import SelError  # noqa: E402

BOX = """
g(v) = \\x. x * (1.0 - x) * v(x)
one(x) = 1.0 + 0.0 * x
gx(v) = \\x. '[x] g(v)(x)
e0 = @[v: R -> R] int[x: 0.0..1.0] gx(v)(x)^2 st int[x: 0.0..1.0] g(v)(x)^2 = 1
e0 via eigen disc v: cheb(16) quad 24
e1 = @[w: R -> R] int[x: 0.0..1.0] gx(w)(x)^2
  st int[x: 0.0..1.0] g(w)(x)^2 = 1, int[x: 0.0..1.0] g(w)(x) * g(v)(x) = 0
e1 via eigen disc w: cheb(16) quad 24
"""


def test_particle_in_a_box_ground_and_excited_to_machine_precision():
    p = sel.Program(BOX)
    w0 = p.run("e0")
    assert w0.converged and w0.reason == "eigensolve"
    assert abs(w0.objective - np.pi ** 2) < 1e-10
    assert w0.violation < 1e-12

    # the first excited state: its orthogonality constraint is a
    # homogeneous linear row, projected out exactly
    w1 = p.run("e1")
    assert w1.converged
    assert abs(w1.objective - 4.0 * np.pi ** 2) < 1e-10
    assert w1.violation < 1e-12
    assert "eigensolve" in w1.note


def test_eigen_agrees_with_the_iterative_route():
    p = sel.Program(BOX)
    we = p.run("e0")
    # the iterative route needs a start to escape v = 0; the eigensolve
    # needs none -- that asymmetry is the feature
    wn = p.run("e0", via="lbfgs >> newton start v: one")
    assert wn.converged
    assert abs(we.objective - wn.objective) < 1e-8 * (1 + abs(wn.objective))


def test_refusals_name_the_shape():
    head = BOX.split("e0 =")[0]
    cases = [
        # a quartic term: not a quadratic form
        ("q = @[v: R -> R] int[x: 0.0..1.0] (gx(v)(x)^2 + g(v)(x)^4)"
         " st int[x: 0.0..1.0] g(v)(x)^2 = 1\nq via eigen disc v: cheb(8) quad 12",
         "quadratic"),
        # an inhomogeneous linear constraint: not a norm, not homogeneous
        ("q = @[v: R -> R] int[x: 0.0..1.0] gx(v)(x)^2"
         " st int[x: 0.0..1.0] g(v)(x) = 1\nq via eigen disc v: cheb(8) quad 12",
         "unit norm"),
        # no constraint at all: the minimum would be v = 0
        ("q = @[v: R -> R] int[x: 0.0..1.0] gx(v)(x)^2\n"
         "q via eigen disc v: cheb(8) quad 12",
         "unit norm"),
    ]
    for body, needle in cases:
        with pytest.raises(SelError) as e:
            sel.Program(head + body).run("q")
        assert "via eigen" in str(e.value)
        assert needle in str(e.value)


def test_null_norm_directions_are_dropped_and_said():
    # p[2] appears in neither the objective nor the norm: a numerically
    # null direction of B, which the witness must surface, not hide
    src = """
q = @[p: [3]] p[0]^2 + 2.0 * p[1]^2 st p[0]^2 + p[1]^2 = 1
q via eigen
"""
    w = sel.Program(src).run("q")
    assert w.converged
    assert abs(w.objective - 1.0) < 1e-12          # min over the circle
    assert any("null norm directions" in c for c in w.caveats)
    assert w.certified is False
    vals = np.asarray(w["p"])
    assert abs(abs(vals[0]) - 1.0) < 1e-8 and abs(vals[2]) < 1e-12


def test_null_directions_are_minimized_over_not_zeroed():
    """F98: the norm misses p[2]; the objective must still be minimized
    over it (Schur), landing on [1, 0, 2] with objective 1 -- zeroing
    the free direction gave 2 at [0, 1, 0]."""
    src = """
q = @[p: [3]] p[0]^2 + 2.0*p[1]^2 + (p[2] - 2.0*p[0])^2 st p[0]^2 + p[1]^2 = 1
q via eigen
"""
    w = sel.Program(src).run("q")
    assert w.converged and abs(float(w.objective) - 1.0) < 1e-10
    pv = np.asarray(w["p"])
    assert abs(abs(pv[0]) - 1.0) < 1e-8 and abs(pv[1]) < 1e-8
    assert abs(pv[2] - 2.0 * pv[0]) < 1e-8


def test_unbounded_and_indefinite_shapes_are_refused():
    """F98: an objective unbounded along a norm-null direction, and an
    indefinite "norm", are refusals -- never a confident number."""
    s1 = """
q = @[p: [3]] p[0]^2 + 2.0*p[1]^2 - p[2]^2 st p[0]^2 + p[1]^2 = 1
q via eigen
"""
    with pytest.raises(SelError, match="unbounded"):
        sel.Program(s1).run("q")
    s2 = """
q = @[p: [2]] p[0]^2 - 2.0*p[1]^2 st p[0]^2 - p[1]^2 = 1
q via eigen
"""
    with pytest.raises(SelError, match="negative"):
        sel.Program(s2).run("q")
