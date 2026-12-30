"""A min-max answer is certified only where neither player has a better move:
a minimum in x with y held, and a maximum in y with x held. A vanishing
gradient alone used to certify the origin of y^2 - x^2, the worst point for both.
"""
import numpy as np
import pytest

import sel
from sel.compiler import compile_source


def interpreted(src):
    w = sel.Program(src).run("g")
    return w.converged, w.certified, w.note


def compiled(src):
    if "extragradient" in src:
        pytest.skip("extragradient is not compiled")
    scope = {"__name__": "compiled"}
    exec(compile_source(src, strict=True), scope)
    _, info = scope["program"]().g_solve()
    return info["converged"], bool(info["converged"]) and not info["caveats"], info.get("note", "")


RUNS = pytest.mark.parametrize("run", [interpreted, compiled])
VIA = pytest.mark.parametrize("via", ["gda(0.1, 2000)", "extragradient(0.1, 2000)"])


@RUNS
@VIA
@pytest.mark.parametrize("game,who", [
    ("@[x: R] ^[y: R] y^2 - x^2", "first"),             # the worst point for both
    ("@[x: R] ^[y: R] y^2 + x^2", "second"),
    ("@[x: R] ^[y: R] 0 - x^2 - y^2", "first"),
    ("@+[x: R] _[y: R] x^2 + y^2", "first"),             # maximised first
    ("@[x: R] ^[y: R] x^3 - y^2", "first"),             # no curvature, and still a way down
    ("@[x: [2]] ^[y: R] x[0]^2 + x[1]^2 - 3 x[0] x[1] - y^2", "first"),
])
def test_a_level_point_a_player_would_leave(run, via, game, who):
    converged, certified, note = run(f"g = {game}\ng via {via}\n")
    assert converged is False and not certified
    assert f"the {who} player's choice is not a" in note


@RUNS
@VIA
@pytest.mark.parametrize("game", [
    "@[x: R] ^[y: R] x^2 - y^2",
    "@[x: R] ^[y: R] (x - 1)^2 + 0.5 x y - (y - 2)^2",
    "@[x: R] ^[y: R] x y + 0.5 x^2 - 0.5 y^2",
    "@[x: R] ^[y: R] x^4 - y^4",                        # level to third order
    "@[x: R] ^[y: R] x y",                              # no curvature for either
    "@+[x: R] _[y: R] 0 - x^2 + y^2 + x y",
])
def test_an_equilibrium_is_certified(run, via, game):
    converged, certified, _ = run(f"g = {game}\ng via {via}\n")
    assert converged and certified


@RUNS
@pytest.mark.parametrize("game", ["@[x: R] ^[y: R] abs(x) - y^2", "@[x: R] ^[y: R] x^2 - relu(y)^2"])
def test_a_kink_withholds_the_certificate(run, game):
    _, certified, note = run(f"g = {game}\ng via gda(0.1, 500)\n")
    assert not certified and "not smooth" in note


@pytest.mark.parametrize("seed", range(12))
def test_random_quadratic_games(seed):
    """x.A x + x.B y - y.C y, against the eigenvalues of A and C, from its
    stationary point (the origin)."""
    r = np.random.default_rng(seed)
    A, C = (M + M.T for M in r.normal(size=(2, 2, 2)))
    if seed % 3 == 0:
        A = A @ A + np.eye(2)
        C = C @ C + np.eye(2)
    B = r.normal(size=(2, 2))
    w = sel.Program("g = @[x: [2]] ^[y: [2]] x . (A x) + x . (B y) - y . (C y)\ng via gda(0.01, 10)",
                    dict(A=A, B=B, C=C)).run("g")
    assert w.certified == bool(np.linalg.eigvalsh(A)[0] > 0 and np.linalg.eigvalsh(C)[0] > 0)


@RUNS
def test_bilinear_games_from_near_their_equilibrium(run):
    """What is left of the gradient is a tolerance, not a way down."""
    src = ("g = @[x: [3]] ^[y: [3]] x . y + 0.01 (x . x) - 0.01 (y . y) + x[0] - y[1]\n"
           "g via gda(0.1, 12000)\n")
    converged, certified, _ = run(src)
    assert converged and certified
