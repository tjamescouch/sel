"""A subscript is a whole number.

The interpreter used to cut a real subscript to its whole part without a word:
`v[u[k]]` with u = 0.5 read v[0], and `v[x]` for an unknown x gave an objective
with a gradient of zero. The compiled program raised JAX's own TypeError for
the same lines, so the two disagreed. Now both refuse a real subscript, and
both accept one the program rounded with floor(...)."""
import numpy as np
import pytest

import sel
from sel import compiler

V = "v[i: 0..40] = 10 i\n"


def both(src, name):
    g = {}
    exec(compiler.compile_source(V + src), g)
    out = getattr(g["program"](), name)
    return (np.asarray(sel.Program(V + src).eval(name)),
            np.asarray(out() if callable(out) else out))


@pytest.mark.parametrize("src, want", [
    ("a = v[floor(2.5)]\n", 20),
    ("a[k: 0..4] = v[floor(k / 2)]\n", [0, 0, 10, 10, 20]),
    ("a[k: 0..4] = v[floor(k / 2) + 1]\n", [10, 10, 20, 20, 30]),
    ("a[k: 0..4] = v[2 floor(k / 2)]\n", [0, 0, 20, 20, 40]),
    ("a[k: 0..4] = v[floor(1.5 k) - k]\n", [0, 0, 10, 10, 20]),
    ("a[k: 0..4] = v[2^k]\n", [10, 20, 40, 80, 160]),
    ("a[k: 0..4] = v[mod(k, 3)]\n", [0, 10, 20, 0, 10]),
    ("a = v[1..3]\n", [10, 20, 30]),
])
def test_whole_subscripts_work_the_same_both_ways(src, want):
    for got in both(src, "a"):
        assert got.tolist() == want


@pytest.mark.parametrize("src, what", [
    ("u[k: 0..4] = k / 2\na[k: 0..4] = v[u[k]]\n", "u[k]"),
    ("a = v[2.5]\n", "2.5"),
    ("a = v[4 / 2]\n", "4 / 2"),
    ("a[k: 0..4] = v[2.0^k]\n", "2.0^k"),
    ("a[k: 0..4] = v[floor(k / 2) + 0.5]\n", "floor(k / 2) + 0.5"),
])
def test_a_real_subscript_is_refused_both_ways_and_says_what_to_write(src, what):
    with pytest.raises(sel.SelError) as e:
        sel.Program(V + src).eval("a")
    assert f"{what} is real" in str(e.value) and f"floor({what})" in str(e.value)
    g = {}
    exec(compiler.compile_source(V + src), g)
    with pytest.raises(IndexError) as e:
        out = g["program"]().a
        out() if callable(out) else out
    assert f"{what} is real" in str(e.value)


def test_an_unknown_as_a_subscript_is_refused_not_solved_with_a_zero_gradient():
    with pytest.raises(sel.SelError, match="x is real"):
        sel.Program(V + "f = @[x: R] (x - 2.2)^2 + v[x]\n").run("f")
    w = sel.Program(V + "f = @[x: R] (x - 2.2)^2 + v[floor(x)] / 1000\n").run("f")
    assert abs(float(np.asarray(sel.Program(V + "f = @[x: R] (x - 2.2)^2 + v[floor(x)] / 1000\n").eval("f"))) - 2.2) < 1e-6
    assert w.converged
