"""What `sel compile --strict` accepts must run, and mean what sel means.

Each of these used to compile and then crash (an AttributeError, a
RecursionError, "'dict' object is not callable") or answer wrongly."""
import numpy as np
import pytest

import sel
from sel import SelError
from sel.compiler import CompileError, compile_source


def compiled(src):
    scope = {"__name__": "compiled"}
    exec(compile_source(src, strict=True), scope)
    return scope["program"]()


@pytest.mark.parametrize("src,name,want", [
    # a function that returns a selection's answer
    ("g(a) = @[z: R] (z - a)^2\ny = g(0.5)\n", "y", 0.5),
    ("g(a) = @[z: [2]] (z - [a, 1.0]) . (z - [a, 1.0])\ny = g(0.5) + g(1.5)\n", "y", [2.0, 2.0]),
    # a solved function, called
    ("p = @[u: 0..1 -> R] int[x: 0..1] (u(x) - x)^2\np via newton disc u: cheb(5)\ny = p(0.5)\n",
     "y", 0.5),
    ("p = @[u: 0..1 -> R] int[x: 0..1] (u(x) - x)^2\np via newton disc u: cheb(5)\n"
     "y = (p 0.5) + p(0.25)\n", "y", 0.75),
    # a name that clashes with a helper of the generated code
    ("top = 3.0\ny = top + 1\n", "top", 3.0),
])
def test_it_runs_and_agrees(src, name, want):
    v = getattr(compiled(src), name)
    np.testing.assert_allclose(v() if callable(v) else v, want, atol=1e-9)
    np.testing.assert_allclose(np.asarray(sel.Program(src).eval(name)), want, atol=1e-9)


@pytest.mark.parametrize("src,says", [
    ("a = b + 1\nb = a + 1\n", "'a' is defined in terms of itself"),
    ("a = @[x: R] (x - b)^2\nb = a + 1\n", "'a' is defined in terms of itself"),
    ("f(x) = g(x)\ng(x) = f(x)\ny = f(1.0)\n", "'f' is defined in terms of itself"),
    ("s[t: 0..3] = s[t-1] + 1\n", "a recurrence starts from base cases: s[0] = ..."),
    ("s[t: 0..3] = s[t-2] + 1\ns[0] = 1.0\n", "it needs base cases for s[1]"),
    ("s[t: 0..3] = s[t] + 1\ns[0] = 1.0\n", "s may only be read at earlier steps"),
    ("x = 3.0\ny = x(2.0)\n", "x is not a function"),
    ("v = [1.0, 2.0]\ny = v(1)\n", "v is not a function"),
    ("k = 2.0 3.0\ny = k(1.0)\n", "k is not a function"),
    # solved as a minimum, an equation can stop where it does not hold
    ("r(a) = @[x: R] 0 st x^2 = a\nr via root\nf = @[a: R] (r(a) - 2)^2\nf via newton start a: 3.0\n",
     "'r': via root is not compiled yet"),
])
def test_it_is_refused_by_name(src, says):
    with pytest.raises(CompileError) as e:
        compile_source(src, strict=True)
    assert says in str(e.value)


@pytest.mark.parametrize("src", ["a = b + 1\nb = a + 1\n", "x = 3.0\na = x(2.0)\n",
                                 "a[t: 0..3] = a[t-2] + 1\na[0] = 1.0\n"])
def test_sel_refuses_them_too(src):
    with pytest.raises(SelError):
        sel.Program(src).eval("a")


def test_without_strict_only_the_cycle_is_a_stub():
    scope = {"__name__": "compiled"}
    exec(compile_source("a = b + 1\nb = a + 1\nc = 2.0\n"), scope)
    p = scope["program"]()
    assert float(p.c()) == 2.0
    with pytest.raises(NotImplementedError, match="defined in terms of itself"):
        p.a()


def test_a_number_known_only_when_it_runs_is_named():
    p = compiled("f(x) = x + 1\nk = f(1.0) f(2.0)\ny = k(1.0)\n")
    with pytest.raises(TypeError, match="k is not a function"):
        p.y()
