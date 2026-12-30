"""A compiled solve that says converged is not at a saddle.

`x[0] x[1]` over the half disc has its minimum, -1/2, on the circle. The zero
start is stationary and `x[0] >= 0` is tight there, but nothing presses on it:
its multiplier is zero, so it blocks one side only. The compiled check took it
for a wall on both sides, found no way down along it, and called the origin
converged. The family below is that problem at random: an indefinite quadratic
on a ball, cut by planes through the start, where any number of the planes may
be tight with no force on them.
"""
import sys

import numpy as np
import pytest

import certfuzz
import sel
from sel._prelude import cone_way_down
from sel.compiler import compile_source


def compiled(src, data=None):
    scope = {"__name__": "compiled"}
    exec(compile_source(src, data=data or {}), scope)
    p, info = scope["program"](**(data or {})).f_solve()
    return np.atleast_1d(np.asarray(p["x"])), info


def test_the_half_disc():
    src = "f = @[x: [2]] x[0] x[1] st x[0]^2 + x[1]^2 <= 1, x[0] >= 0\n"
    x, info = compiled(src)
    assert info["converged"] and info["objective"] == pytest.approx(-0.5, abs=1e-8)
    assert x == pytest.approx([0.5 ** 0.5, -0.5 ** 0.5], abs=1e-6)
    assert float(sel.Program(src).run("f").objective) == pytest.approx(-0.5, abs=1e-8)


def cut_ball(seed):
    """(source, objective, planes): min x.Qx st ||x||^2 <= 1 and A x >= 0."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 5))
    Q = rng.integers(-2, 3, size=(n, n))
    Q = Q + Q.T
    A = np.eye(n, dtype=int)[rng.permutation(n)[:int(rng.integers(1, n + 1))]]
    if rng.random() < 0.4:
        extra = rng.integers(-1, 2, size=(1, n))
        A = np.vstack([A, extra]) if np.any(extra) else A
    dot = lambda c: " + ".join(f"{int(v)}*x[{i}]" for i, v in enumerate(c))
    src = ("f = @[x: [%d]] " % n
           + " + ".join(f"{int(Q[i, j])}*x[{i}]*x[{j}]" for i in range(n) for j in range(n))
           + " st " + " + ".join(f"x[{i}]^2" for i in range(n)) + " <= 1"
           + "".join(f", {dot(a)} >= 0" for a in A) + "\n")
    return src, (lambda x: float(x @ Q @ x)), A


def lower(f, A, x, rng):
    """A clearly lower point of the cut ball near x, or None. Shares no code with sel."""
    x = x / max(1.0, np.linalg.norm(x))
    for r in (1e-1, 1e-2):
        for d in rng.normal(size=(2000, x.size)):
            y = x + r * d / np.linalg.norm(d)
            y = y / max(1.0, np.linalg.norm(y))
            if np.all(A @ y >= 0) and f(y) < f(x) - 1e-3 * r * r - 1e-7:
                return y
    return None


@pytest.mark.parametrize("seed", range(12))
def test_the_family_against_the_interpreter(seed):
    src, f, A = cut_ball(seed)
    x, info = compiled(src)
    w = sel.Program(src).run("f")
    assert w.converged and info["converged"], (src, info)
    for at in (x, np.atleast_1d(np.asarray(w["x"]))):
        assert lower(f, A, at, np.random.default_rng(seed)) is None, src
    # both are local solvers: they may stop in different minima, not at a worse kind of point
    assert min(info["objective"], float(w.objective)) <= 1e-9


@pytest.mark.parametrize("seed", [100, 104, 109, 114, 125, 140])
@pytest.mark.parametrize("family", ["poly1", "quad2", "bilin"])
def test_what_breaks_certificates_does_not_break_converged(seed, family):
    p = certfuzz.FAMILIES[family](np.random.default_rng(seed))
    x, info = compiled(certfuzz.source(p))
    if info["converged"]:
        assert certfuzz.feasible(p, x, 1e-6 * (1 + np.max(np.abs(x))))
        assert certfuzz.refute(p, x, np.random.default_rng(seed)) is None or info["caveats"]


@pytest.mark.parametrize("st", ["x[0] >= 0", "x[0] >= 0, x[1] <= 1, x[1] >= -1"])
def test_a_simple_bound_with_no_force_on_it(st):
    """Bounds alone go to L-BFGS-B, which had the same blind spot."""
    src = f"f = @[x: [2]] x[0] x[1] + x[0]^4 + x[1]^4 st {st}\nf via lbfgs\n"
    x, info = compiled(src)
    assert info["converged"] and info["objective"] == pytest.approx(-0.125, abs=1e-8)


def test_a_corner_that_is_a_minimum_is_one():
    """x[0] x[1] over the quadrant: the way down is outside it, and with few
    tight constraints that is decided, not guessed."""
    src = "f = @[x: [2]] x[0] x[1] st x[0]^2 + x[1]^2 <= 1, x[0] >= 0, x[1] >= 0\n"
    _, info = compiled(src)
    assert info["converged"] and info["objective"] == pytest.approx(0, abs=1e-9)
    assert sel.Program(src).run("f").certified


def test_an_inflection_is_not_a_minimum():
    """Zero curvature: only the objective can tell."""
    for tail in ("", " st x[0] >= -1, x[1] <= 5", " st x[0] + x[1] <= 5"):
        _, info = compiled(f"f = @[x: [2]] x[0]^3 + x[1]^2{tail}\nf via lbfgs\n")
        assert info["converged"] is False and "lower" not in info.get("stop", ""), tail
        assert "a lower point nearby" in info["caveats"]


@pytest.mark.parametrize("x", ["x: R", "x >= 0"])
@pytest.mark.parametrize("body, start", [("exp(-x)", 20.0), ("1 + exp(-x)", 14.0), ("1 / (1 + x)", 3e5)])
def test_a_flat_tail_is_not_an_inflection(body, start, x):
    """It falls for ever, so there is always a lower point further out: the
    solve is done, and its x is not a determined value."""
    src = f"f = @[{x}] {body}\nf via lbfgs start x: {start}\n"
    w, (_, info) = sel.Program(src).run("f"), compiled(src)
    for converged, caveats in ((w.converged, w.caveats), (info["converged"], info["caveats"])):
        assert converged and "a lower point nearby" in caveats and "unlocalized" in caveats
    assert not w.certified and "flat tail" in info["note"]


def test_a_small_gradient_far_from_the_minimum():
    """An objective in small units passes the gradient test at its start."""
    _, info = compiled("f = @[x: [1]] 1e-20 (x[0] - 3)^2\n")
    assert info["converged"] is False and "Newton step" in info["note"]


def test_float32_rules_nothing_out(tmp_path):
    """The curvature differences mean nothing in float32, so the check is not
    made and the answer is not called converged."""
    import subprocess
    (tmp_path / "p.py").write_text(compile_source("f = @[x: [2]] ||x - 1||^2\n"))
    out = subprocess.run(
        [sys.executable, "-c", "import p; print(p.program().f_solve()[1])"], cwd=tmp_path,
        env={**__import__("os").environ, "SEL_F32": "1"}, capture_output=True, text=True)
    assert "'converged': None" in out.stdout and "did not run" in out.stdout, out.stderr


@pytest.mark.parametrize("seed", range(40))
def test_the_cone_search_is_exact(seed):
    """Against brute force: is y.S y negative anywhere in A y <= 0?"""
    rng = np.random.default_rng(seed)
    n, m = int(rng.integers(2, 4)), int(rng.integers(1, 5))
    S = rng.normal(size=(n, n))
    S = S + S.T + 1.5 * np.eye(n) * rng.random()
    A = rng.normal(size=(m, n))
    y, decided = cone_way_down(S, A)
    assert decided
    Y = rng.normal(size=(200_000, n))
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    Y = Y[np.all(Y @ A.T <= 0, axis=1)]
    least = np.min(np.einsum("ki,ij,kj->k", Y, S, Y)) if len(Y) else 0.0
    if y is None:
        assert least >= -1e-6
    else:
        assert np.all(A @ y <= 1e-8 * np.linalg.norm(A, axis=1))
        assert float(y @ S @ y) <= least + 1e-6


def test_too_many_idle_constraints_are_not_decided():
    """x.Qx on the positive orthant is copositivity: beyond the faces that can
    be tried, finding no way down proves nothing."""
    S = np.ones((30, 30)) - np.eye(30)          # copositive, not positive definite
    y, decided = cone_way_down(S, -np.eye(30))
    assert y is None and not decided
