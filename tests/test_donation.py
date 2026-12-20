"""First-order solvers reuse their buffers from step to step. That must cost
the caller nothing: the start they passed stays readable, and so does every
point a solver returned. And SEL_F32=1 means single precision all through."""
import os
import subprocess
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import sel
from sel import _prelude as P
from sel.solvers import methods

START = np.arange(6.0)


def f(x, key=None):
    return jnp.sum((x - 1.0) ** 2)


def heavy(x, g, m):                       # a rule with one state per tensor
    m = 0.9 * m + g
    return x - 0.05 * m, m


def twin(x, g, a, b):                     # two states that are the same array
    return x - 0.05 * g, g, g


SOLVERS = {
    "adam": lambda x: methods.adam(f, x, steps=5),
    "sgd": lambda x: methods.sgd(f, x, steps=5),
    "compiled adam": lambda x: P.first_order("adam", f, x, 0.01, 5),
    "compiled sgd": lambda x: P.first_order("sgd", f, x, 0.01, 5),
    "compiled rule": lambda x: P.rule_solve(heavy, 1, f, x, lambda z: [z], 5),
    "compiled twin": lambda x: P.rule_solve(twin, 2, f, x, lambda z: [z], 5),
}


@pytest.mark.parametrize("name", SOLVERS)
def test_the_start_survives(name):
    x0 = jnp.asarray(START)
    a, _ = SOLVERS[name](x0)
    b, _ = SOLVERS[name](x0)              # reads x0 again
    np.testing.assert_array_equal(np.asarray(x0), START)
    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), START)


def test_the_step_takes_over_its_buffers():
    step = methods._prepare_first_order(f)
    x, m, v = (jnp.asarray(START + k) for k in range(3))
    step(x, m, v, 1.0, 0.01, 0.0, 0.0, 5.0, jax.random.PRNGKey(0))
    assert x.is_deleted() and m.is_deleted() and v.is_deleted()


@pytest.mark.parametrize("states", ["m", "a b"])
def test_an_interpreted_rule(states):
    body = {"m": "step(x, g, m) = (x - 0.05 * m2, m2) where m2 = 0.9 * m + g",
            "a b": "step(x, g, a, b) = (x - 0.05 * g, g, g)"}[states]
    src = body + "\nfit = @[x: [3]] ||x - 2||^2\nfit via rule(step) steps 200"
    w = sel.Program(src).run("fit")
    np.testing.assert_allclose(np.asarray(w.value), 2.0, atol=1e-3)


def test_constrained_solves_keep_the_points_between_rounds():
    w = sel.Program("fit = @[x: [2]] ||x||^2 st x[0] + x[1] = 1\n"
                    "fit via adam(0.02, 400)").run("fit")
    np.testing.assert_allclose(np.asarray(w.value), 0.5, atol=1e-2)


TRACE = """
import jax, jax.numpy as jnp
{load}
real, seen = jax.jit, []
def spy(fn, *a, **k):
    g = real(fn, *a, **k)
    def call(*x):
        seen.append(str(jax.make_jaxpr(fn)(*x)))
        return g(*x)
    return call
jax.jit = spy
x, _ = P.first_order("adam", lambda x, key=None: jnp.sum((x - 1.0) ** 2), jnp.zeros(8), 0.01, 5)
print(x.dtype, len(seen) > 0, any("f64" in s for s in seen))
"""


def traced(value):
    path = P.__file__                     # as a compiled program has it: alone
    load = ("import importlib.util as u\n"
            f"s = u.spec_from_file_location('p', {path!r})\n"
            "P = u.module_from_spec(s); s.loader.exec_module(P)")
    return subprocess.run([sys.executable, "-c", TRACE.format(load=load)],
                          env={**os.environ, "SEL_F32": value},
                          capture_output=True, text=True)


@pytest.mark.parametrize("value, want", [
    ("1", "float32 True False"), ("true", "float32 True False"),
    ("0", "float64 True True"), ("", "float64 True True")])
def test_one_precision_all_through(value, want):
    out = traced(value)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.strip() == want


@pytest.mark.parametrize("how", ["compiled", "sel"])
def test_an_unreadable_switch_is_refused(how):
    out = traced("yes please") if how == "compiled" else subprocess.run(
        [sys.executable, "-c", "import sel; sel.Program"], capture_output=True, text=True,
        env={**os.environ, "SEL_F32": "yes please"})
    assert out.returncode != 0
    assert "SEL_F32 must be 1 or true" in out.stderr
