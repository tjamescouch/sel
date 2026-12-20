"""w.problem: the objective, constraints, curvature and residuals a witness
was judged on, at any point. w.spectrum: the eigenvalues via eigen found."""
import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402


def test_the_objective_around_the_answer():
    w = sel.Program("e = @[x: R] (x - 2)^2 + 0.1 sin(5 x)\n").run("e")
    q = w.problem
    assert q.names == ["x"] and q.point == pytest.approx([float(w["x"])])
    assert q.objective(q.point) == pytest.approx(w.objective, rel=1e-14)
    xs = np.linspace(-1, 4, 601)                 # more than one block
    f = (xs - 2) ** 2 + 0.1 * np.sin(5 * xs)
    assert np.allclose(q.objective(xs[:, None]), f, atol=1e-14)


def test_an_argmax_keeps_its_sign_and_its_curvature_is_positive():
    w = sel.Program("e = @+[x: [2]] 3 - x[0]^2 - 4 x[1]^2\n").run("e")
    q = w.problem
    assert q.objective([1.0, 1.0]) == pytest.approx(-2.0)
    assert q.violation(np.zeros((5, 2))).tolist() == [0.0] * 5      # no constraints
    vals, dirs = q.curvature()
    assert np.allclose(vals, [2, 8]) and np.allclose(np.abs(dirs), np.eye(2))


def test_constraints_and_the_curvature_they_allow():
    """On x0 + x1 + x2 = 1 with F = x0^2 + 2 x1^2 + 3 x2^2, against the
    projected matrix built by hand. x2 <= 0.1 is tight and takes one more."""
    src = "e = @[x: [3]] x[0]^2 + 2 x[1]^2 + 3 x[2]^2 st x[0] + x[1] + x[2] = 1"
    w = sel.Program(src + "\n").run("e")
    q = w.problem
    P = np.eye(3) - np.ones((3, 3)) / 3
    want = np.sort(np.linalg.eigvalsh(P @ np.diag([2.0, 4, 6]) @ P))[1:]
    vals, dirs = q.curvature()
    assert np.allclose(vals, want) and np.allclose(dirs.sum(axis=1), 0, atol=1e-12)
    assert np.allclose(q.violation([[1.0, 0, 0], [1, 1, 0]]), [0, 1])
    tight = sel.Program(src + ", x[2] <= 0.1\n").run("e").problem
    vals, dirs = tight.curvature()
    assert vals == pytest.approx([3.0], rel=1e-6)   # along (1, -1, 0)/sqrt 2
    assert tight.constraints([0.5, 0.4, 0.3])[1] == pytest.approx([0.2])


def test_a_saddle_shows_its_negative_curvature():
    w = sel.Program("e = @[x: [2]] x[0]^2 - x[1]^2\n").run("e")
    assert w.converged is False
    assert np.allclose(w.problem.curvature()[0], [-2, 2])


def test_names_cover_matrices_functions_and_modes():
    src = ("e = @[W: [2, 2], u: R -> R] ||W||^2 + int[t: 0..1] (u(t) - t)^4\n"
           "e via lbfgs disc u: cheb(3) quad 2\n")
    q = sel.Program(src).run("e").problem
    assert q.names == ["W[0, 0]", "W[0, 1]", "W[1, 0]", "W[1, 1]",
                       "u.c[0]", "u.c[1]", "u.c[2]"]
    # the strategy's own quadrature (2 points: t^4 reads 7/36, not 1/5)
    assert q.objective(np.zeros(7)) == pytest.approx(7 / 36, rel=1e-12)


@pytest.mark.parametrize("objective", [
    "||y - X w||^2", "sum((y - X w)^2)", "fid(w) + 0.0 ||w||^2",
    "E[(a, b) ~ D] (b - a . w)^2", "+[i: 0..19] (y[i] - X[i] . w)^2",
    "+[i] (y[i] - X[i] . w)^2", "+[i] (y[i] - +[j] X[i, j] w[j])^2"])
def test_residuals_however_the_fit_is_written(objective):
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(20, 3)), rng.normal(size=20)
    src = ("fid(v) = 0.5 ||y - X v||^2\n" "D = data(X, y)\n"
           f"fit = @[w: [3]] {objective}\n")
    if "~ D" not in objective:
        src = src.replace("D = data(X, y)\n", "")
    w = sel.Program(src, data={"X": X, "y": y}).run("fit")
    want = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    (text, r), = w.problem.residuals()
    assert "-" in text and np.allclose(r, want, atol=1e-7)


@pytest.mark.parametrize("norm", [1, 2])
def test_the_eigen_spectrum_is_the_energy_ladder(norm):
    src = ("e = @[u: R -> R] int[x: 0..1] ('[x] f(x))^2 st int[x: 0..1] f(x)^2 = NORM\n"
           "  where f(x) = x (1 - x) u(x)\n"
           "e via eigen disc u: cheb(16) quad 40\n").replace("NORM", str(norm))
    w = sel.Program(src).run("e")
    ks = np.arange(1, 5)
    assert w.spectrum[0] == pytest.approx(w.objective, rel=1e-12)
    assert np.allclose(w.spectrum[:4], norm * np.pi ** 2 * ks ** 2, rtol=1e-8)


def test_pull_back_lands_on_the_equalities():
    w = sel.Program("e = @[x: [2]] x[0] st ||x||^2 = 1\n"
                    "e via lbfgs start x: [-1.0, 0.1]\n").run("e")
    q = w.problem
    X = q.pull_back(q.point + np.linspace(-1, 1, 9)[:, None] * q.curvature()[1][0])
    assert np.allclose((X ** 2).sum(axis=1), 1, atol=1e-12)
    assert np.ptp(X[:, 1]) > 1.3 and q.objective(X).argmin() == 4
    free = sel.Program("e = @[x: R] x^2 st x >= 1\n").run("e").problem
    assert free.pull_back([[0.0]]) == [[0.0]]        # no equality, no move


def test_residuals_take_the_ranges_the_sum_has():
    """An offset shortens the index, and two indices give a matrix."""
    M = np.arange(12.0).reshape(3, 4) ** 1.5
    w = sel.Program("e = @[a: R, b: R] +[i, t] (M[i, t+1] - a M[i, t] - b)^2\n",
                    data={"M": M}).run("e")
    (_, r), = w.problem.residuals()
    a, b = float(w["a"]), float(w["b"])
    assert np.allclose(r, M[:, 1:] - a * M[:, :-1] - b, atol=1e-9)


def test_residuals_of_one_helper_called_twice():
    """F151: the second call was taken for a repeat of the first."""
    rng = np.random.default_rng(2)
    X, U = rng.normal(size=(6, 2)), rng.normal(size=(4, 2))
    y, v = rng.normal(size=6), 50 + rng.normal(size=4)
    src = ("fid(w, A, b) = ||b - A w||^2\n"
           "fit = @[w: [2]] fid(w, X, y) + fid(w, U, v) + fid(w, X, y)\n")
    w = sel.Program(src, data=dict(X=X, y=y, U=U, v=v)).run("fit")
    got = [r for _, r in w.problem.residuals()]
    assert len(got) == 2                    # the repeat is one residual
    assert np.allclose(got[0], y - X @ w["w"]) and np.allclose(got[1], v - U @ w["w"])


@pytest.mark.parametrize("line", ["y[i] - a x[i] + b", "b + y[i] - a x[i]",
                                  "b - (a x[i] - y[i])", "-(a x[i]) + (b + y[i])"])
def test_residuals_whatever_the_order_of_the_terms(line):
    x, y = np.arange(5.0), np.array([1.0, 2, 4, 3, 7])
    w = sel.Program(f"fit = @[a: R, b: R] +[i] ({line})^2\n", data=dict(x=x, y=y)).run("fit")
    (_, r), = w.problem.residuals()
    assert np.allclose(r, y - w["a"] * x + w["b"])


def test_a_sum_squared_is_no_residual():
    w = sel.Program("fit = @[a: [3]] +[i] (a[i] + 1)^2\n").run("fit")
    assert w.problem.residuals() == []


@pytest.mark.parametrize("program", [
    "fit = @[w: [2]] ||r||^2 where r = y - X w",
    "fit = @[w: [2]] +[i] r[i]^2 where r[i] = y[i] - X[i] . w",
    "fit = @[w: [2]] +[i] d^2 where d = y[i] - X[i] . w",
    "fit = @[w: [2]] ||s||^2 where s = r\n                                 r = y - X w",
    "fid(w) = ||r||^2 where r = y - X w\nfit = @[w: [2]] fid(w)"])
def test_residuals_of_a_difference_with_a_name(program):
    """F158: the square was of a name, so nothing was listed."""
    rng = np.random.default_rng(4)
    X, y = rng.normal(size=(6, 2)), rng.normal(size=6)
    w = sel.Program(program + "\n", data=dict(X=X, y=y)).run("fit")
    (text, r), = w.problem.residuals()
    assert "-" in text and np.allclose(r, y - X @ w["w"])


def test_a_named_parameter_squared_is_no_residual():
    w = sel.Program("fit = @[a: [3]] ||v||^2 where v = 2 a\n").run("fit")
    assert w.problem.residuals() == []
