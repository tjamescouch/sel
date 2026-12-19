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


def test_both_assembly_routes_agree_on_nearly_degenerate_bases(monkeypatch):
    """Problems past EIGEN_ONE_PASS assemble their matrices in blocks. Force
    that route on the aufbau's ill-conditioned radial bases and hold it to
    the one-pass answers: same energies, same verdicts, same caveats. The
    three orbitals the program gives to newton are asked for via eigen too,
    because they are the hardest ones."""
    import importlib
    import pathlib
    eigen = importlib.import_module("sel.solvers.eigen")
    src = (pathlib.Path(__file__).parents[1]
           / "examples/files/aufbau/aufbau.sel").read_text()
    hard = {"c3d": "eigen disc dd3: cheb(72) quad 130",
            "c4f": "eigen disc f4: cheb(72) quad 130",
            "z3d": "eigen disc x3: cheb(88) quad 150"}

    def orbitals():
        p = sel.Program(src)
        return {n: p.run(n, via=hard.get(n))
                for n in ("c1s", "c2s", "c2p", "z1s", "z2p", *hard)}
    one = orbitals()
    monkeypatch.setattr(eigen, "EIGEN_ONE_PASS", 1)
    blocks = orbitals()
    for n, a in one.items():
        b = blocks[n]
        assert (a.converged, a.caveats) == (b.converged, b.caveats), n
        # the hard three carry directions their norm form cannot see (c4f:
        # condition 4e12), and how the rounding falls there moves the energy
        # by up to 6e-10. Neither route certifies them, and both say why.
        assert a.certified == (n not in hard), n
        if n in hard:
            assert a.caveats == ["numerically null norm directions"], n
        bar = 1e-8 if n in hard else 1e-10
        assert abs(a.objective - b.objective) <= bar * (1 + abs(a.objective)), n
