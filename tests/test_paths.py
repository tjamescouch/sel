"""examples/files/paths: shortest paths as selections. The Bellman recurrence must
hit the exact Dijkstra fixed point, the argmax (the LP dual of shortest path)
must match it, scipy's HiGHS on the same dual must match it, and A* must agree
with all of them while settling fewer cells than Dijkstra. Smaller grid here
for speed; the example's 32x32 runs in examples/files/paths/run.py."""
import importlib.util
import pathlib

import numpy as np
import pytest

pytest.importorskip("jax")

here = pathlib.Path(__file__).parent.parent / "examples" / "files" / "paths"
_spec = importlib.util.spec_from_file_location("paths_reference", here / "reference.py")
reference = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(reference)

import sel  # noqa: E402

N = 16


@pytest.fixture(scope="module")
def solved():
    c = reference.make_cost(N, seed=7)
    start, goal = (1, 1), (N - 3, N - 3)
    V0 = np.full((N, N), 1e9)
    V0[goal] = 0.0
    M = np.ones((N, N)); M[goal] = 0.0
    data = dict(c=c, V0=V0, M=M, n=N, K=3 * N, gi=goal[0], gj=goal[1])
    prog = sel.Program((here / "paths.sel").read_text(), data=data)
    bell = np.asarray(prog.eval("bell"))
    w = prog.run("field")
    return data, prog, bell, w, c, start, goal


def test_recurrence_reaches_its_fixed_point(solved):
    data, prog, _, _, _, _, _ = solved
    K = data["K"]
    assert np.array_equal(np.asarray(prog.eval(f"V[{K}]")),
                          np.asarray(prog.eval(f"V[{K - 1}]")))


def test_bellman_equals_dijkstra_exactly(solved):
    _, _, bell, _, c, _, goal = solved
    assert np.max(np.abs(bell - reference.dijkstra(c, goal))) == 0.0


def test_argmax_matches_bellman(solved):
    # the dual field is a potential, defined up to a constant: read from the goal
    _, _, bell, w, _, _, goal = solved
    assert w.converged
    u = np.asarray(w["u"])
    assert np.max(np.abs((u - u[goal]) - bell)) < 1e-4


def test_scipy_lp_matches_bellman(solved):
    _, _, bell, _, c, _, goal = solved
    assert np.max(np.abs(reference.lp(c, goal) - bell)) < 1e-6


def test_astar_agrees_and_settles_fewer_cells(solved):
    _, _, bell, _, c, start, goal = solved
    a_cost, a_done = reference.astar(c, start, goal)
    d_cost, d_done = reference.dijkstra_visits(c, start, goal)
    assert a_cost == pytest.approx(d_cost, abs=1e-12)
    assert a_cost == pytest.approx(bell[start], abs=1e-12)
    assert int(a_done.sum()) < int(d_done.sum())


def test_the_downhill_walk_pays_exactly_v_start(solved):
    _, _, bell, _, c, start, _ = solved
    path = reference.backtrack(bell, start)
    assert c[tuple(path[:-1].T)].sum() == pytest.approx(bell[start], abs=1e-9)
