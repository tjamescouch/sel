"""A subscript outside its axis raises, computed or not, interpreted or compiled.

JAX reads an index past the end as the last entry and says nothing, so
v[2 i] and v[idx[i]] could return the wrong entry of a tensor. Constant
subscripts were already refused. Compiled, an explicit range that a shifted
subscript overran repeated the last entry, and v[-3..-1] was empty.
"""
import re

import numpy as np
import pytest

import sel
from sel import SelError
from sel.compiler import CompileError, compile_source

HEAD = "v = [1.0, 2.0, 3.0]\nidx = [0, 1, 5]\nA = [[1.0, 2.0], [3.0, 4.0]]\n"


def interpreted(src):
    p = sel.Program(src)
    return p.run("a") if "a" in p.selections() else np.asarray(p.eval("a"))


def compiled(src):
    scope = {"__name__": "compiled"}
    exec(compile_source(src, strict=True), scope)
    p = scope["program"]()
    if hasattr(p, "a_solve"):
        return p.a_solve()
    return np.asarray(p.a() if callable(p.a) else p.a)


def both_refuse(src, says):
    said = []
    for run, error in ((interpreted, SelError), (compiled, IndexError)):
        with pytest.raises(error, match=re.escape(says)) as e:
            run(src)
        said.append(str(e.value))
    assert said[0] == said[1]


@pytest.mark.parametrize("line,where,index,axis,n", [
    ("a[i: 0..2] = v[2 i]", "v[2 i]", 4, 0, 3),
    ("a[i: 0..2] = v[idx[i]]", "v[idx[i]]", 5, 0, 3),
    ("a = v[idx]", "v[idx]", 5, 0, 3),
    ("a[i] = v[i] v[3 - i]", "v[3 - i]", 3, 0, 3),
    ("a[i: 0..2] = +[j: 0..2] v[i + j]", "v[i + j]", 3, 0, 3),
    ("a[i: 0..1] = A[0, 2 i]", "A[0, 2 i]", 2, 1, 2),
    ("a[i: 0..1] = v[0 - 4 (i + 1)]", "v[0 - 4 (i + 1)]", -4, 0, 3),
    ("g(k) = v[k]\na = g(5)", "v[k]", 5, 0, 3),
    ("a[0] = 0.0\na[t: 0..3] = a[t-1] + v[2 t]", "v[2 t]", 4, 0, 3),
    ("a[i: 0..1] = p[1]\n  where p[0] = 1.0 i, p[t: 0..3] = p[t-1] + q[t-1] + v[2 t],\n"
     "        q[0] = 0.0, q[t: 0..3] = q[t-1] + p[t-1]", "v[2 t]", 4, 0, 3),
    ("a = int[t: 0..1] v[floor(4 t)]", "v[floor(4 t)]", 3, 0, 3),
    ("a = E[p ~ data(v)] v[floor(p)]", "v[floor(p)]", 3, 0, 3),
])
def test_a_value(line, where, index, axis, n):
    both_refuse(HEAD + line + "\n",
                f"{where}: index {index} is out of bounds for axis {axis}, which has {n} entries")


@pytest.mark.parametrize("line", [
    "a = @[x: R] (x - 1)^2 + +[i: 0..2] v[2 i]",
    "a = @[x: R] (x - 1)^2 st x >= +[i: 0..2] v[2 i]",
    "a = @[x: R] (x - 1)^2 + +[i: 0..2] v[2 i]\na via adam(0.1, 20)",
    "a = @[x: R] ^[y: R] x^2 - y^2 + +[i: 0..2] v[2 i]\na via gda(0.1, 20)",
    "g(x) = @[z: R] (z - x)^2 + +[i: 0..2] v[2 i]\na = @[x: R] (g(x) - 1)^2",
])
def test_a_solve(line):
    """The solver runs inside a jit, where nothing can raise: the answer is asked."""
    both_refuse(HEAD + line + "\n", "v[2 i]: index 4 is out of bounds for axis 0")


def test_a_subscript_that_follows_the_unknown():
    both_refuse(HEAD + "a = @[x: R] (x - 5)^2 + v[floor(x)]\n",
                "v[floor(x)]: index 5 is out of bounds for axis 0")


@pytest.mark.parametrize("line,says", [
    ("a[i: 0..2] = v[i + 1]", "index 'i' runs to 2, past the end"),
    ("a = +[i: 0..2] v[i + 1]", "index 'i' runs to 2, past the end"),
    ("a = +[i: 0..2] A[i, 0]", "index 'i' runs to 2, past the end"),
    ("a[i: 0..1] = v[i - 1]", "index 'i' starts at 0 but v[i - 1] needs i >= 1"),
    ("a = v[-4..-1]", "the slice -4..-1 runs past axis 0"),
    ("a = v[1..3]", "the slice 1..3 runs past axis 0"),
    ("a = v[-1..0]", "the slice runs backwards"),
])
def test_ranges_and_slices(line, says):
    both_refuse(HEAD + line + "\n", says)


@pytest.mark.parametrize("line,want", [
    ("a = v[-3..-1]", [1, 2, 3]), ("a = v[1..-1]", [2, 3]), ("a = v[-1..2]", [3]),
    ("a = A[:, -1..-1]", [[2], [4]]), ("a = A[-2..-1, 0]", [1, 3]),
    ("a[i: 0..1] = v[2 i]", [1, 3]), ("a[i: 0..2] = v[2 - i]", [3, 2, 1]),
    ("a[i: 0..2] = v[0 - i]", [1, 3, 2]),
    ("a[0] = 0.0\na[t: 0..1] = a[t-1] + v[2 t]", [0, 3]),
    ("a[i: 0..1] = v[i + 1] - v[i]", [1, 1]),
])
def test_what_is_in_range_still_runs(line, want):
    for run in (interpreted, compiled):
        assert np.array_equal(run(HEAD + line + "\n"), want), run.__name__


@pytest.mark.parametrize("seed", range(20))
def test_random_subscripts_against_numpy(seed):
    """v[a i + b j + c] on random ranges: numpy raises exactly where sel does."""
    rng = np.random.default_rng(seed)
    n, I, J = (int(k) for k in rng.integers(2, 6, 3))
    a, b, c = (int(k) for k in rng.integers(-2, 3, 3))
    src = (f"v[k: 0..{n - 1}] = 1.0 k\n"
           f"a[i: 0..{I - 1}, j: 0..{J - 1}] = v[{a} * i + {b} * j + {c}]\n").replace("+ -", "- ")
    try:
        want = np.arange(float(n))[a * np.arange(I)[:, None] + b * np.arange(J) + c]
    except IndexError:
        both_refuse(src, "is out of bounds for axis 0")
        return
    for run in (interpreted, compiled):
        assert np.array_equal(run(src), want)


def test_a_recurrence_may_read_a_tensor_called_v():
    """The generated step had a local of that name."""
    src = HEAD + "a[0] = 1.0\na[t: 0..2] = a[t-1] + v[t]\n"
    assert np.array_equal(compiled(src), [1, 3, 6]) and np.array_equal(interpreted(src), [1, 3, 6])


LOOP = """cost(u) = x[3]^2 + 0.1 (u . u)
  where x[t: 0..3] = 0.9 x[t-1] + u[{}]
        x[0] = 1
a = @[u: [3]] cost(u)
"""


@pytest.mark.parametrize("run", [interpreted, compiled])
def test_a_solve_through_a_recurrence(run):
    got = run(LOOP.format("t - 1"))
    u = got["u"] if run is interpreted else got[0]["u"]
    # linear-quadratic: u = -g (0.729 + g.u) / 0.1, with g the weight of each step
    g = np.array([0.81, 0.9, 1.0])
    np.testing.assert_allclose(u, -0.729 * g / (0.1 + g @ g), atol=1e-9)


@pytest.mark.parametrize("run,error", [(interpreted, SelError), (compiled, IndexError)])
def test_a_solve_through_a_recurrence_that_overruns(run, error):
    with pytest.raises(error, match=re.escape("u[2 (t - 1)]")):
        run(LOOP.format("2 (t - 1)"))


def test_a_subscript_in_an_inner_objective_nobody_reads_the_value_of():
    """The outer objective uses where the inner minimum is, not its value, so
    nothing it computes depends on v[2 i]; some versions of JAX drop it."""
    src = HEAD + "g(x) = @[z: R] (z - x)^2 + +[i: 0..2] v[2 i]\na = @[x: R] (g(x) - 1)^2\n"
    for via in ("newton", "lbfgs", "adam(0.1, 20)"):
        with pytest.raises(SelError, match=re.escape("v[2 i]")):
            interpreted(src + f"a via {via}\n")


@pytest.mark.parametrize("line,says", [
    ("a = column(T, 5)", "column(A, 5): index 5 is out of bounds for axis 1, which has 3 entries"),
    ("a = column(T, 0 - 4)", "column(A, -4): index -4 is out of bounds for axis 1, which has 3 entries"),
    ("a = xent(v, 5)", "xent(logits, label): index 5 is out of bounds for axis 0, which has 3 entries"),
    ("a = xent(v, 0 - 4)", "xent(logits, label): index -4 is out of bounds for axis 0"),
    ("a = xent(v, 0/0)", "xent(logits, label): index nan is out of bounds for axis 0"),
    ("a[i: 0..2] = xent(v, idx[i])", "xent(logits, label): index 5 is out of bounds for axis 0"),
    ("a = E[k ~ data(idx)] xent(v, k)", "xent(logits, label): index 5 is out of bounds for axis 0"),
    ("a = @[z: [3]] (E[k ~ data(idx)] xent(z, k)) + ||z||^2", "xent(logits, label): index 5 is out of bounds"),
    ("a = v[floor(0/0)]", "v[floor(0 / 0)]: index nan is out of bounds for axis 0, which has 3 entries"),
    ("a = v[1 - floor(0/0)]", "index nan is out of bounds for axis 0"),
    ("a = v[floor(1/0)]", "index inf is out of bounds for axis 0"),
    ("a = A[1, floor(0/0)]", "index nan is out of bounds for axis 1"),
    ("a[i: 0..2] = v[floor(log(1.0 i - 1))]", "index nan is out of bounds for axis 0"),
    ("a = int[t: 0..1] v[floor(sqrt(t - 0.5))]", "index nan is out of bounds for axis 0"),
    ("a[0] = 0.0\na[t: 0..2] = a[t-1] + v[floor(sqrt(1.0 - t))]", "index nan is out of bounds for axis 0"),
    ("a = @[x: R] (x - 1)^2 + v[floor(log(x - 3))]", "index nan is out of bounds for axis 0"),
])
def test_what_else_reads_one_entry(line, says):
    """A column, a label and a NaN rounded by floor were read as the last
    column, the last class and entry 0."""
    both_refuse(HEAD + "T = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n" + line + "\n", says)


def test_a_label_known_to_be_wrong_does_not_compile():
    src = HEAD + "a = @[z: [3]] xent(z, 5) + ||z||^2\n"
    says = "xent(logits, label): index 5 is out of bounds for axis 0, which has 3 entries"
    with pytest.raises(SelError, match=re.escape(says)):
        interpreted(src)
    with pytest.raises(CompileError, match=re.escape(says)):
        compiled(src)


LAST = np.log(np.sum(np.exp([1.0, 2.0, 3.0]))) - 3      # xent(v, 2)


@pytest.mark.parametrize("line,want", [
    ("a = column(T, 2)", [3, 6]), ("a = column(T, -1)", [3, 6]), ("a = column(T, 0)", [1, 4]),
    ("a = [xent(v, 0), xent(v, 2), xent(v, -1)]", [2 + LAST, LAST, LAST]),
    ("a[i: 0..2] = xent(v, i)", [2 + LAST, 1 + LAST, LAST]),
    ("a = E[k ~ data([0, 2])] xent(v, k)", 1 + LAST),
    ("a = v[floor(2.7)]", 3), ("a = v[-floor(1.2)]", 3), ("a = v[floor([0.5, 2.5])]", [1, 3]),
])
def test_in_range_they_are_what_they_were(line, want):
    for run in (interpreted, compiled):
        np.testing.assert_allclose(run(HEAD + "T = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]\n" + line + "\n"), want,
                                   rtol=1e-14)


ROWS = sel.evaluator.CHUNK_ROWS + 3       # past this many, a chunk at a time
SQUARES = "a = @[z: [3]] E[(i, y) ~ D] (z[i] - y)^2"


def over_rows(line, bad=None, rows=ROWS, **sizes):
    """The answer both ways of running, row `bad` holding a 3, which is past the end of v.
    `sizes` are given to the compiled program in place of its own CHUNK_ROWS and CHUNK."""
    i = np.arange(rows) % 3
    data = {"I": i.copy(), "Y": np.array([1.0, 2.0, 3.0])[i]}
    if bad is not None:
        data["I"][bad] = 3
    src = "D = data(I, Y)\nv = [1.0, 2.0, 3.0]\n" + line + "\n"

    def by_sel():
        p = sel.Program(src, data=data)
        return next(iter(p.run("a").values.values())) if "a" in p.selections() else p.eval("a")

    def by_compiler():
        scope = {"__name__": "compiled"}
        exec(compile_source(src, data=data, strict=True), scope)
        scope.update(sizes)
        p = scope["program"](**data)
        if not hasattr(p, "a_solve"):
            return p.a() if callable(p.a) else p.a
        got = p.a_solve()[0]
        return next(iter(got.values())) if isinstance(got, dict) else got

    return (by_sel, SelError), (by_compiler, (IndexError, CompileError))


CHUNK = sel.evaluator.CHUNK
IN_ROWS = {
    "value": "a = E[(i, y) ~ D] v[i]",
    "solve": SQUARES,
    "recurrence": "f(i) = s[2]\n  where s[0] = 0.0, s[t: 0..2] = s[t-1] + v[i]\na = E[(i, y) ~ D] f(i)",
    "nested": "a = E[(i, y) ~ D] E[p ~ data([0.0, 1.0])] p v[i]",
    "times zero": "a = E[(i, y) ~ D] (y + 0 v[i])",
}


@pytest.mark.parametrize("kind,bad", [(k, b) for k in ("value", "solve")
                                      for b in (0, CHUNK // 2, CHUNK - 1, CHUNK, ROWS - 1)]
                         + [(k, CHUNK // 2) for k in ("recurrence", "nested", "times zero")])
def test_one_bad_row_among_many_is_refused(kind, bad):
    """More rows than CHUNK_ROWS are averaged a chunk at a time. Wherever the
    bad one is: in the first chunk, on its edge, in the last incomplete one.
    The compiler reads row 0 of a solve itself, and refuses that one."""
    where = "z[i]" if kind == "solve" else "v[i]"
    for run, error in over_rows(IN_ROWS[kind], bad):
        with pytest.raises(error, match=re.escape(f"{where}: index 3 is out of bounds for axis 0, which has 3 entries")):
            run()


@pytest.mark.parametrize("kind,want", [("value", 2), ("solve", [1, 2, 3]), ("recurrence", 4), ("nested", 1),
                                       ("times zero", 2)])
def test_many_rows_in_range(kind, want):
    """The solve differentiates a jax.checkpoint, which JAX 0.6 refuses with a check inside."""
    for run, _ in over_rows(IN_ROWS[kind]):
        np.testing.assert_allclose(np.asarray(run()), want, rtol=1e-4 if kind != "solve" else 1e-9)


def test_many_rows_with_a_selection_in_each_and_no_subscript(monkeypatch):
    """checkify, which the checks need, cannot run such a row on JAX 0.10.
    Smaller chunks, because the row is slow on JAX 0.6."""
    sizes = {"CHUNK_ROWS": 100, "CHUNK": 40}
    for name, size in sizes.items():
        monkeypatch.setattr(sel.evaluator, name, size)
    line = "g(c) = @[z: R] (z - c)^2 + 0.1 z^4\na = @[x: R] E[(i, y) ~ D] (g(x y) - y)^2"
    for run, _ in over_rows(line, rows=102, **sizes):
        np.testing.assert_allclose(np.asarray(run()), 2.0023, atol=1e-3)
