"""via eigen past 2048 coefficients: assembled in blocks, the same answer."""
import importlib

import numpy as np
import pytest

import sel

eigen = importlib.import_module("sel.solvers.eigen")

BOX = """
first = @[v: (R, R, R) -> R] int[x: -1..1, y: -1..1, z: -1..1] (('[x] u(x, y, z))^2 + ('[y] u(x, y, z))^2 + ('[z] u(x, y, z))^2)
  st int[x: -1..1, y: -1..1, z: -1..1] u(x, y, z)^2 = 1
  where u(x, y, z) = (1 - x^2) (1 - y^2) (1 - z^2) v(x, y, z)
first via eigen disc v: cheb(K, K, K) quad Q
"""

STATES = """
one = @[v: R -> R] int[x: -1..1] ('[x] u(x))^2
  st int[x: -1..1] u(x)^2 = 1
  where u(x) = (1 - x^2) v(x)
one via eigen disc v: cheb(16) quad 40
u1(x) = (1 - x^2) v(x)
two = @[w: R -> R] int[x: -1..1] ('[x] u(x))^2
  st int[x: -1..1] u(x)^2 = 1, int[x: -1..1] u(x) u1(x) = 0
  where u(x) = (1 - x^2) w(x)
two via eigen disc w: cheb(16) quad 40
"""


def test_blocks_assemble_what_one_pass_does(monkeypatch):
    def solve():
        p = sel.Program(STATES)
        return p.run("one"), p.run("two")
    whole = solve()
    monkeypatch.setattr(eigen, "EIGEN_ONE_PASS", 0)
    monkeypatch.setattr(eigen, "EIGEN_BLOCK", 7)         # does not divide 16
    blocks = solve()
    for a, b, exact in zip(whole, blocks, (np.pi ** 2 / 4, np.pi ** 2)):
        assert a.converged and b.converged
        assert float(b.objective) == pytest.approx(float(a.objective), abs=1e-11)
        assert float(b.objective) == pytest.approx(exact, abs=1e-10)


def test_a_box_past_the_old_limit_hits_the_exact_energy():
    w = sel.Program(BOX.replace("K", "14").replace("Q", "22")).run("first")     # 2744
    assert w.converged and w.violation < 1e-12
    assert float(w.objective) == pytest.approx(3 * np.pi ** 2 / 4, abs=1e-10)


def test_past_the_new_limit_it_still_refuses():
    with pytest.raises(sel.SelError, match="9261 unknowns is past its 8192 limit"):
        sel.Program(BOX.replace("K", "21").replace("Q", "22")).run("first")
