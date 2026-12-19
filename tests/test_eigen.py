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


def test_nearly_degenerate_basis_is_not_refused_as_unbounded():
    """F102: in a nearly degenerate Gaussian basis the objective along
    the norm's near-null directions is rounding noise, and the noise can
    be slightly negative -- that is a direction to drop, not a reason to
    refuse a bounded problem (a harmonic oscillator here)."""
    x = np.linspace(-10, 10, 400)
    h = x[1] - x[0]
    K = (2 * np.eye(400) - np.eye(400, k=1) - np.eye(400, k=-1)) / (2 * h * h)
    src = "q = @[c: [N]] sum(c * (H c)) st sum(c * (B c)) = 1\nq via eigen"
    for n in (24, 28):           # 28 was refused; neighbours must agree
        P = np.exp(-(x[:, None] - np.linspace(-6, 6, n)) ** 2 / 18) * np.sqrt(h)
        H = P.T @ (K + np.diag(x ** 2 / 2)) @ P
        B = P.T @ P
        w = sel.Program(src, data={"N": n, "H": H, "B": B}).run("q")
        assert w.converged, w.note
        # the oscillator's ground state is 0.5; this box-and-basis pair
        # sits just above it, and must never dive below
        assert 0.5 <= float(w.objective) < 0.61, (n, float(w.objective))


def test_absent_variable_is_minimised_even_beside_a_nearly_null_one():
    """F103: the drop-or-minimise choice is per direction. p[2] is absent
    from the norm and p[3] nearly so; both must be minimised over here,
    where the elimination is exact structure, not a collapse -- zeroing
    them reported objective 2 at [0, 1, 0, 0] as converged."""
    src = """
q = @[p: [4]] p[0]^2 + 2.0*p[1]^2 + (p[2] - 2.0*p[0])^2 + (0.00001*p[3] - 0.5*p[0])^2 st p[0]^2 + p[1]^2 + 0.000000000000001*p[3]^2 = 1
q via eigen
"""
    w = sel.Program(src).run("q")
    assert w.converged, w.note
    assert float(w.objective) <= 1.0001, float(w.objective)
    pv = np.asarray(w["p"])
    assert abs(abs(pv[0]) - 1.0) < 1e-3 and abs(pv[1]) < 1e-3
    assert abs(pv[3] - 50000.0 * pv[0]) < 50.0


def test_extra_variable_beside_a_nearly_degenerate_basis_is_not_refused():
    """F102, second round: an extra unknown the norm never mentions, coupled
    to a nearly degenerate basis by a square, kept tripping the 'zero
    curvature with a linear coupling' refusal -- the absent test compared
    each null direction with the same limit that selected it, so it was
    vacuous. The refusals now demand an EXACTLY zero B-action; nearly-null
    directions are dropped instead, and this sum of squares solves."""
    x = np.linspace(-10, 10, 400)
    h = x[1] - x[0]
    K = (2 * np.eye(400) - np.eye(400, k=1) - np.eye(400, k=-1)) / (2 * h * h)
    src = ("q = @[c: [N], s: [1]] sum(c * (H c)) + (s[0] - 3.0*sum(m * c))^2 "
           "st sum(c * (B c)) = 1\nq via eigen")
    for n in (14, 28):
        P = np.exp(-(x[:, None] - np.linspace(-6, 6, n)) ** 2 / 18) * np.sqrt(h)
        H = P.T @ K @ P                      # kinetic only
        B = P.T @ P
        m = P[200] / np.sqrt(h)
        w = sel.Program(src, data={"N": n, "H": H, "B": B, "m": m}).run("q")
        assert w.converged, (n, w.note)
        # a sum of squares cannot fall below 0, and without s this basis
        # gives ~0.0122; s is minimised over, so it cannot raise it either
        assert 0.0 <= float(w.objective) < 0.0130, (n, float(w.objective))


def test_truly_unbounded_problems_refuse_even_with_inexact_zeros():
    """F130: the exact-zero gate alone let truly unbounded problems
    through whenever the norm's zero along the direction was inexact
    (0.3/0.7 coefficients, a projected linear constraint). Hard signals
    -- order-anorm negative curvature or coupling, far above anything
    basis rounding produces (measured: |s0| <= 1e-13 anorm and |C| <=
    3e-8 anorm in the nearly degenerate sweeps) -- refuse regardless."""
    cases = [
        # negative curvature along an inexact null direction
        "q = @[p:[2]] 0.0-(p[0])^2 st (0.3*p[0]+0.7*p[1])^2 = 1\nq via eigen",
        # the same through a projected linear constraint
        "q = @[p:[3]] p[0]^2 - p[2]^2 st p[0]^2 = 1, p[0]+p[1]+p[2] = 0.0\n"
        "q via eigen",
        # zero curvature with an order-anorm coupling (a bilinear form)
        "q = @[p:[3]] (0.3*p[0]+0.7*p[1])*(p[0]-p[1]+p[2]) "
        "st (0.3*p[0]+0.7*p[1])^2 = 1\nq via eigen",
    ]
    for src in cases:
        with pytest.raises(SelError, match="unbounded"):
            sel.Program(src).run("q")


def test_rounding_scale_positive_curvature_does_not_hide_a_coupling():
    """F131: the coupling refusal ran only along FLAT directions, and
    flat was judged against s0max alone. When every null-direction
    curvature is rounding, s0max is rounding too, so a +1e-16 counted
    as positive curvature: the coupling test was skipped and the
    elimination divided by noise -- some unbounded bilinear objectives
    converged, one of them at an ordinary-looking 0.514. Flatness is
    now judged against the problem's scale (anorm) as well."""
    cases = [
        # converged at -7.5e15 before the fix
        "e = @[p:[2]] (0.3*p[0]+0.7*p[1])*(p[0]-p[1]) "
        "st (0.3*p[0]+0.7*p[1])^2 = 1\ne via eigen",
        # converged at 0.514 before the fix -- a normal-looking answer
        "e = @[p:[2]] (0.92*p[0]+0.37*p[1])*(0.61*p[0]-0.15*p[1]) "
        "st (0.92*p[0]+0.37*p[1])^2 = 1\ne via eigen",
    ]
    for src in cases:
        with pytest.raises(SelError, match="unbounded"):
            sel.Program(src).run("e")


@pytest.mark.parametrize("small", [1.0, 1e-3, 1e-6, 1e-9])
def test_an_unbounded_coupling_is_refused_beside_a_small_curvature(small):
    """F131: one small real curvature among the directions the norm misses
    lifted the bar's rounding floor, and whether the unbounded direction was
    refused or "solved" came down to the sign of a rounding error."""
    rng = np.random.default_rng(5)

    def form(v):
        return "(" + " + ".join(f"({c})*p[{i}]" for i, c in enumerate(v)) + ")"
    for _ in range(6):
        a, b, c = rng.uniform(-1, 1, (3, 4)).round(2)
        with pytest.raises(SelError, match="unbounded below"):
            sel.Program(f"e = @[p: [4]] {form(a)}*{form(b)} + {small:.9f}*{form(c)}^2 "
                        f"st {form(a)}^2 = 1\ne via eigen\n").run("e")
        # bounded: that small curvature itself carries the coupling
        w = sel.Program(f"e = @[p: [4]] {form(a)}^2 + {small:.9f}*{form(a)}*{form(c)} "
                        f"+ {small:.9f}*{form(c)}^2 st {form(a)}^2 = 1\ne via eigen\n").run("e")
        assert w.converged and float(w.objective) == pytest.approx(1 - small / 4, abs=1e-6)
