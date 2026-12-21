"""A sum-of-squares objective: the witness says whether its minimum is a
solution. "Converged" alone cannot: the gradient vanishes at a best
compromise too (convection report, 21 Dec 2026, issue 6.2)."""
import pytest

pytest.importorskip("jax")
import sel                                             # noqa: E402

LEAD = "the objective is a sum of squares"


def run(src, target):
    return sel.Program(src).run(target)


def test_a_root_is_called_one():
    w = run("""
f(x, y) = (x^2 + y^2 - 4)^2 + (x - y)^2
r = @[x: R, y: R] f(x, y)
r via newton start x: 1.0, y: 2.0
""", "r")
    assert w.converged and w.squares[2] is True
    assert LEAD in w.note and "they all do" in w.note


def test_a_best_fit_is_not_called_a_root():
    """x^2 + y^2 + 1 = 0 has no solution; the minimum is a compromise."""
    w = run("""
g = @[x: R, y: R] (x^2 + y^2 + 1)^2 / 4 + 3 (x - y - 1)^2
g via newton start x: 1.0, y: 2.0
""", "g")
    assert w.converged and w.objective > 0.1
    assert w.squares[2] is False
    assert "a best fit, not a solution of them" in w.note


def test_between_the_two_the_number_is_shown_without_a_verdict():
    w = run("""
m = @[x: R] (x - 1)^2 + (x - 1.0002)^2
m via newton start x: 3.0
""", "m")
    assert w.converged and w.squares[2] is None
    assert LEAD in w.note and "a residual" in w.note
    assert "they all do" not in w.note and "best fit" not in w.note


def test_squares_through_helpers_norms_sums_and_weights():
    w = run("""
Ra = 50.0
miss(a, b) = ||a - 1||^2 / Ra^2 + ||b - 2||^2
k = @[u: [3], v: [3]] miss(u, v) + (+[i: 0..2] (u[i] - v[i] + 1)^2) + 2 ||u[0] - 1||^2
k via newton
""", "k")
    assert w.squares is not None and w.squares[2] is True


@pytest.mark.parametrize("body", [
    "(x - 1)^2 + (y - 2)^2 - x y",          # a term that is not a square
    "(x - 1)^2 - (y - 2)^2 + y^4",          # a square subtracted
    "(x - 1)^2 + y^2 + 1 / (1 + x^2)",      # positive, but not a square
    "c (x - 1)^2 + y^2 where c = 1 + x^2",  # a weight the unknown changes
    "(x - 1)^3 + y^2 + x^4",                # an odd power
])
def test_anything_else_is_left_alone(body):
    w = run(f"h = @[x: R, y: R] {body}\nh via lbfgs start x: 0.5, y: 0.5\n", "h")
    assert w.squares is None and LEAD not in w.note


def test_a_constrained_or_maximised_problem_is_left_alone():
    w = run("c = @[x: R, y: R] (x - 1)^2 + (y - 2)^2 st x + y = 1\nc via lbfgs\n", "c")
    assert w.squares is None and LEAD not in w.note
