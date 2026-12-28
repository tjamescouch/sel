"""rng, rngstep, rngunit: the random stream a program carries itself.

The reference here shares no code with sel: a step is written on lists of 32
bits, and a jump is that many plain steps."""
import math
import pathlib

import numpy as np
import pytest

import sel
from sel.compiler import compile_source
from sel.values import SelError

CYCLE = 2**32 - 1


def step(v):
    b = [v >> i & 1 for i in range(32)]
    b = [b[i] ^ (b[i - 13] if i >= 13 else 0) for i in range(32)]
    b = [b[i] ^ (b[i + 17] if i + 17 < 32 else 0) for i in range(32)]
    b = [b[i] ^ (b[i - 5] if i >= 5 else 0) for i in range(32)]
    return sum(x << i for i, x in enumerate(b))


def spacing(n):
    return next(j for j in range(CYCLE // (n + 1), 0, -1) if math.gcd(j, CYCLE) == 1)


def starts(seed, n):
    """By powers of the step as a function: 2^k steps are the 2^(k-1) twice."""
    cols, e, v, out = [step(1 << i) for i in range(32)], spacing(n), seed, []
    jump = [1 << i for i in range(32)]
    times = lambda m, v: int(np.bitwise_xor.reduce([m[i] for i in range(32) if v >> i & 1] or [0]))  # noqa: E731
    for k in range(32):
        if e >> k & 1:
            jump = [times(cols, c) for c in jump]
        cols = [times(cols, c) for c in cols]
    for _ in range(n):
        v = times(jump, v)
        out.append(v)
    return out


SRC = """T = 400
x[t: 0..T] = rngstep(x[t-1])
x[0] = rng(7, 5)
u = rngunit(x)
coin(p) = s
  where y[t: 0..T] = rngstep(y[t-1])
        y[0] = rng(7, 5)
        s[t: 0..T] = s[t-1] + (rngunit(y[t-1])[0] < p)
        s[0] = 0
n = coin(0.25)[T]
"""


def reference(seed, n, T):
    rows = [starts(seed, n)]
    for _ in range(T):
        rows.append([step(v) for v in rows[-1]])
    return np.array(rows, dtype=np.uint64)


@pytest.mark.parametrize("dtype", ["f64", "f32"])
def test_the_stream_is_the_specified_bits(dtype):
    p = sel.Program(SRC, config={"dtype": dtype})
    want = reference(7, 5, 400)
    assert np.array_equal(np.asarray(p["x"]).astype(np.uint64), want)
    assert np.array_equal(np.asarray(p["u"]).astype(np.float64), (want >> np.uint64(16)) / 65536)
    assert float(p["n"]) == ((want[:400, 0] >> np.uint64(16)) < 16384).sum()


def test_the_compiled_program_draws_the_same():
    p = sel.Program(SRC)
    ns = {}
    exec(compile(compile_source(SRC), "rng_compiled", "exec"), ns)
    c = ns["program"]()
    for name in ("x", "u", "n"):
        v = getattr(c, name)
        assert np.array_equal(np.asarray(v() if callable(v) else v), np.asarray(p[name])), name


def test_a_jump_is_that_many_steps():
    """The largest n has the shortest jump: walk it."""
    n = 2**20
    x = np.asarray(sel.Program(f"x = rng(99, {n})")["x"])
    v = 99
    for k in range(3):
        for _ in range(spacing(n)):
            v = step(v)
        assert v == x[k]


@pytest.mark.parametrize("n", [1, 2, 4, 14, 16, 32, 128, 254, 256])
def test_no_xor_of_neighbouring_streams_is_zero(n):
    """n + 1 = 3, 5, 15, 17, 255, 257 divide the cycle: evenly spaced starts
    would give a xor b = c for whole streams."""
    rows, rank = [int(v) for v in np.asarray(sel.Program(f"x = rng(3, {n})")["x"])[:32]], 0
    while rows:
        v = rows.pop()
        if v:
            rank, low = rank + 1, v & -v
            rows = [r ^ v if r & low else r for r in rows]
    assert rank == min(n, 32)


@pytest.mark.parametrize("src, says", [
    ("y = rng(0, 3)", "from 1 to"), ("y = rng(1.5, 3)", "whole number"),
    ("y = rng(4294967296, 3)", "from 1 to"), ("y = rng(1, 0)", "n is from"),
    ("y = rngstep(0.5)", "whole number"),
    ("y[t: 0..5] = 0.5 y[t-1]\ny[0] = rng(1, 2)", "stay an rng state"),
    ("y[t: 0..5] = rngunit(y[t-1])\ny[0] = rng(1, 2)", "stay an rng state"),
])
def test_refusals(src, says):
    with pytest.raises(SelError, match=says):
        np.asarray(sel.Program(src)["y"])
