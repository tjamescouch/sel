"""examples/files/orbitals on a small basis: the constraints leave exactly one
state of each shell, the one the example names, with no starting guess."""
import pathlib

import numpy as np

import sel

SRC = (pathlib.Path(__file__).parents[1]
       / "examples/files/orbitals/orbitals.sel").read_text()


def test_each_orbital_is_the_one_it_is_called():
    small = SRC.replace("cheb(16, 16, 16) quad 20", "cheb(10, 10, 10) quad 14")
    assert small != SRC
    p = sel.Program(small)
    x, y, z = np.random.default_rng(0).uniform(-2, 2, (3, 400))
    cloud = np.exp(-(x ** 2 + y ** 2 + z ** 2) / 2)
    for name, var, energy, shape in (("s1", "us", 1.5, cloud), ("p2", "up", 2.5, z * cloud),
                                     ("d3", "ud", 3.5, x * y * cloud)):
        w = p.run(name)
        assert w.converged and abs(float(w.objective) - energy) < 0.1, name
        assert not any("degenerate" in c for c in w.caveats), name
        u = np.asarray(w[var](x, y, z))
        assert abs(np.corrcoef(u, shape)[0, 1]) > 0.99, name
