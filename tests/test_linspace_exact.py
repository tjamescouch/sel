"""linspace over an integer grid must land on the integers: masks such as
router.sel's `(bend[b] - pos[i]) >= 0` compare two of them."""
import numpy as np
import pytest

import sel


@pytest.mark.parametrize("lo, hi, n", [(1, 7, 4), (3, 23, 6), (2, 14, 4)])
def test_an_integer_grid_is_exact(lo, hi, n):
    v = np.asarray(sel.Program(f"v = linspace({lo}, {hi}, {n})\n").eval("v"))
    step = (hi - lo) // (n - 1)
    assert v.tolist() == [lo + step * k for k in range(n)]


def test_a_mask_at_the_boundary_holds():
    p = sel.Program("b = linspace(1, 7, 4)\np = linspace(0, 7, 8)\n"
                    "m[i, j] = (b[i] - p[j]) >= 0\n")
    assert float(np.asarray(p.eval("m"))[2, 5]) == 1.0      # 5 - 5 >= 0
