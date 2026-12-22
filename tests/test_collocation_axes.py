"""A free name in a constraint runs over the axis of the argument it is written in."""
import numpy as np

import sel


def test_a_boundary_condition_covers_its_whole_face():
    w = sel.Program("r = @[u: (R, R) -> R] int[x: 0..1, y: 0..10] (u(x, y) - 1)^2 st u(0, y) = 0\n"
            "r via newton disc u: cheb(8, 8)").run("r")
    assert max(abs(float(w["u"](0.0, y))) for y in np.linspace(0, 10, 21)) < 1e-6
