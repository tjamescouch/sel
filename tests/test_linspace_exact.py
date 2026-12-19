"""Grids are exact where they can be: masks such as router.sel's
`(bend[b] - pos[i]) >= 0` compare two of them, so one bit flips an entry."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sel
from sel._prelude import linspace, logspace
from sel.compiler import compile_source

# 50 and up is where a divide the compiler turned into a reciprocal shows
SIZES = [2, 3, 4, 7, 11, 23, 48, 50, 99, 100, 104, 108, 188, 198, 257, 500, 1000]
LINES = [(0, 1), (0, 2), (1, 2), (1, 3), (-7, 1), (3, -2), (5, 7)]


@pytest.mark.parametrize("lo, hi, n", [(1, 7, 4), (3, 23, 6), (2, 14, 4)])
def test_an_integer_grid_is_exact(lo, hi, n):
    v = np.asarray(sel.Program(f"v = linspace({lo}, {hi}, {n})\n").eval("v"))
    step = (hi - lo) // (n - 1)
    assert v.tolist() == [lo + step * k for k in range(n)]


@pytest.mark.parametrize("traced", [False, True])
def test_integer_grids_of_any_size(traced):
    f = jax.jit(linspace, static_argnums=2) if traced else linspace
    for n in SIZES:
        for lo, step in LINES:
            v = np.asarray(f(float(lo), float(lo + step * (n - 1)), n))
            assert v.tolist() == [lo + step * k for k in range(n)], (lo, step, n)


def test_a_mask_at_the_boundary_holds():
    p = sel.Program("b = linspace(1, 7, 4)\np = linspace(0, 7, 8)\n"
                    "m[i, j] = (b[i] - p[j]) >= 0\n")
    assert float(np.asarray(p.eval("m"))[2, 5]) == 1.0      # 5 - 5 >= 0


def test_compiled_code_builds_the_same_grid():
    src = "v = linspace(1, 7, 4)\nw = logspace(-3, 3, 7)\nz = linspace(0, 98, 50)\n"
    p, scope = sel.Program(src), {"__name__": "compiled"}
    exec(compile_source(src), scope)
    out = scope["program"]()
    for name in "vwz":
        got = np.asarray(getattr(out, name)())
        assert np.array_equal(got, np.asarray(p.eval(name))), name


def test_tenths_decades_and_ends():
    assert np.asarray(linspace(0, 1, 11)).tolist() == [k / 10 for k in range(11)]
    assert np.asarray(logspace(-3, 3, 7)).tolist() == [10.0 ** k for k in range(-3, 4)]
    for a, b in np.random.default_rng(0).normal(size=(50, 2)):
        v = np.asarray(linspace(a, b, 13))
        assert v[0] == a and v[-1] == b
        assert np.max(np.abs(v - np.asarray(jnp.linspace(a, b, 13)))) < 1e-15 * (abs(a) + abs(b))


def test_a_traced_grid_differentiates_and_batches():
    g = jax.jacobian(lambda a, b: linspace(a, b, 5), argnums=(0, 1))(1.0, 3.0)
    assert np.allclose(g[1], np.arange(5) / 4) and np.allclose(g[0], 1 - np.arange(5) / 4)
    v = jax.vmap(lambda b: linspace(0.0, b, 5))(jnp.array([4.0, 8.0]))
    assert np.array_equal(v, [[0, 1, 2, 3, 4], [0, 2, 4, 6, 8]])
    assert linspace(2.0, 5.0, 1).tolist() == [2.0] and linspace(2.0, 5.0, 0).shape == (0,)
