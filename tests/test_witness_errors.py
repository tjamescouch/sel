"""Sentences a first-time user was missing: a name defined twice says so,
and a scalar that converged on a flat tail is not certified."""
import numpy as np
import pytest

pytest.importorskip("jax")

import sel  # noqa: E402
from sel.compiler import CompileError, compile_source  # noqa: E402


# ---- defined twice

@pytest.mark.parametrize("src, query, name", [
    ("a = 1\na = 2\n", "a", "'a' is defined 2 times"),
    ("f(x) = 1\nf(y) = 2\n", "f(3)", "'f' is defined 2 times"),
    ("z = w\n  where w = 1,\n        w = 2\n", "z", "'w' is defined 2 times"),
    ("b = 1\nb = 2\nb = 3\n", "b", "'b' is defined 3 times"),
])
def test_two_plain_definitions_say_defined_twice(src, query, name):
    with pytest.raises(sel.SelError) as e:
        sel.Program(src).eval(query)
    assert name in str(e.value)
    assert "a recurrence is one equation" not in str(e.value)


TWICE = "s[t: 0..4] = s[t - 1] + 1\ns[0] = 0\ns[0] = 7\n"
COUPLED = ("a[t: 0..4] = b[t - 1]\na[0] = 1\na[0] = 2\n"
           "b[t: 0..4] = a[t - 1]\nb[0] = 1\n")


@pytest.mark.parametrize("src, query, name", [
    (TWICE, "s", "'s[0]' is defined twice"),
    (COUPLED, "a", "'a[0]' is defined twice"),
    ("s[t] = s[t - 1] + 1\ns[0] = 0\ns[0] = 7\n", "s", "'s[0]' is defined twice"),
])
def test_a_repeated_base_case_is_refused(src, query, name):
    # the interpreter used to keep the last one and the compiler the first
    with pytest.raises(sel.SelError) as e:
        sel.Program(src).eval(query)
    assert name in str(e.value)


@pytest.mark.parametrize("src, name", [
    ("a = 1\na = 2\nb = a + 1\n", "'a' is defined 2 times"),
    (TWICE, "'s[0]' is defined twice"),
    # coupled recurrences compile only inside a where-block
    ("z = a[4]\n  where a[t: 0..4] = b[t - 1], a[0] = 1, a[0] = 2,\n"
     "        b[t: 0..4] = a[t - 1], b[0] = 1\n", "'a[0]' is defined twice"),
])
def test_the_compiler_refuses_the_same_programs(src, name):
    with pytest.raises((CompileError, sel.SelError)) as e:
        compile_source(src, strict=True)
    assert name in str(e.value)


def test_recurrences_and_strategies_are_not_second_definitions():
    y = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
    p = sel.Program("s[t] = s[t - 1] + y[t]\ns[0] = y[0]\n", data={"y": y})
    assert np.allclose(p.eval("s"), np.cumsum(y))
    two = sel.Program("f[t: 0..6] = f[t - 1] + f[t - 2]\nf[0] = 0\nf[1] = 1\n")
    assert np.allclose(two.eval("f"), [0, 1, 1, 2, 3, 5, 8])
    assert float(sel.Program("a = 1\na via newton\n").eval("a")) == 1.0


# ---- a flat tail

RIDGE = ("R(l) = @[w: [d]] (+[i] (ytr[i] - Xtr[i] . w)^2) + l (w . w)\n"
         "R via newton\n"
         "tune = @[l >= 0] (+[i] (yva[i] - Xva[i] . R(l))^2)\n"
         "tune via lbfgs\n")


def ridge(signal, noise, seed=0, n=10, d=8, m=60):
    rng = np.random.default_rng(seed)
    w = signal * rng.normal(size=d)
    Xtr, Xva = rng.normal(size=(n, d)), rng.normal(size=(m, d))
    return {"Xtr": Xtr, "Xva": Xva, "d": d,
            "ytr": Xtr @ w + noise * rng.normal(size=n),
            "yva": Xva @ w + noise * rng.normal(size=m)}


def closed_form(data, l):
    X, y = data["Xtr"], data["ytr"]
    w = np.linalg.solve(X.T @ X + l * np.eye(X.shape[1]), X.T @ y)
    return float(np.sum((data["yva"] - data["Xva"] @ w) ** 2))


def test_a_monotone_validation_loss_is_converged_but_unlocalized():
    data = ridge(0.0, 1.0)
    # make the tail one-sided: validation targets that the training fit
    # only ever makes worse, so the loss falls all the way to |yva|^2
    w0 = np.linalg.solve(data["Xtr"].T @ data["Xtr"], data["Xtr"].T @ data["ytr"])
    data["yva"] = -0.1 * data["Xva"] @ w0
    top = float(np.sum(data["yva"] ** 2))
    curve = [closed_form(data, l) for l in (0.0, 1.0, 1e2, 1e4, 1e6, 1e8)]
    assert all(a > b for a, b in zip(curve, curve[1:])) and curve[-1] > top
    w = sel.Program(RIDGE, data=data).run("tune")
    l = float(np.asarray(w["l"]))
    assert w.converged
    assert float(w.objective) == pytest.approx(closed_form(data, l), rel=1e-9)
    assert "unlocalized" in w.caveats and not w.certified
    assert "scaling l by 10" in w.note and "flat tail" in w.note


def test_a_mild_ridge_that_wants_no_penalty_stays_certified():
    data = ridge(1.0, 0.0)
    w = sel.Program(RIDGE, data=data).run("tune")
    assert float(np.asarray(w["l"])) == pytest.approx(0.0, abs=1e-6)
    assert w.certified and w.caveats == []


@pytest.mark.parametrize("via", ["lbfgs", "newton", "nelder"])
@pytest.mark.parametrize("body, at", [
    ("(x - 2.0)^2", 2.0),
    ("0.000001 (x - 2.0)^2", 2.0),       # a small unit is not a flat tail
    ("5000.0 + (x - 30.0)^2 / 1000.0", 30.0),
    ("(x + 2.0)^2", -2.0),
])
def test_a_real_minimum_is_never_called_flat(via, body, at):
    w = sel.Program(f"e = @[x: R] {body}\ne via {via}\n").run("e")
    assert "unlocalized" not in w.caveats, w.note
    if "0.000001" not in body:           # there the tolerance stops it early
        assert float(np.asarray(w["x"])) == pytest.approx(at, abs=1e-2)


@pytest.mark.parametrize("via", ["lbfgs", "newton", "nelder", "grid"])
@pytest.mark.parametrize("body", [
    "exp(-x)",                  # far below its value a decade inward
    "-1.0 / (1.0 + exp(-x))",
    "exp(x)",                   # the tail on the negative side
])
def test_a_tail_is_seen_whatever_method_lands_on_it(via, body):
    w = sel.Program(f"e = @[x: R] {body}\ne via {via}\n").run("e")
    assert w.converged and not w.certified
    assert "unlocalized" in w.caveats or "edge of the search grid" in w.caveats


def test_a_maximum_is_judged_the_same_way():
    tail = sel.Program("e = argmax[x: R] (1.0 - exp(-x))\ne via lbfgs\n").run("e")
    assert tail.converged and "unlocalized" in tail.caveats
    top = sel.Program("e = argmax[x: R] -(x - 3.0)^2\ne via lbfgs\n").run("e")
    assert top.certified


def test_a_level_periodic_minimum_is_not_a_tail():
    # ten times 2 pi is another minimum, exactly as deep
    w = sel.Program("e = @[x: R] -cos(x)\ne via newton start x: 6.0\n").run("e")
    assert float(np.asarray(w["x"])) == pytest.approx(2 * np.pi)
    assert w.certified


def test_a_bound_that_ends_the_tail_is_a_determined_answer():
    w = sel.Program("e = @[x: R] exp(-x) st x <= 4.0\ne via lbfgs\n").run("e")
    assert float(np.asarray(w["x"])) == pytest.approx(4.0)
    assert w.certified
