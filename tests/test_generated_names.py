"""A program may name its variables anything sel allows. The compiler's code
needs names of its own, and none of them may stand in for the program's: a
variable `v` read by a recurrence once compiled to an UnboundLocalError.

Each program here uses a variable, NAME, where generated code is around it.
Every name that code introduces or calls must be one no program can have: it
starts with an underscore, or the compiler renames the program's own."""
import ast
import re

import jax
import numpy as np
import pytest

from sel.compiler import CompileError, Compiler, compile_source, made
from sel.program import prelude_stmts

PLAIN = "zq_plain"
LIBRARY = {d.name for d in prelude_stmts()}

# (the program, what to read from it). Its other names all start with q, so
# that none of them is a name the generated code uses.
PROGRAMS = {
    "recurrence": ("NAME = [1, 2, 3, 4]\nqs[qt: 0..3] = qs[qt-1] + NAME[qt]\nqs[0] = 1", "qs"),
    "recurrence-in-a-function": (
        "NAME = [1, 2, 3, 4]\nqf(qa) = qs[3] where qs[qt: 0..3] = qa qs[qt-1] + NAME[qt], qs[0] = 1\n"
        "qr = qf(2)", "qr"),
    "coupled-recurrences": (
        "NAME = [1, 2, 3, 4]\nqf(qa) = qs[3] + qw[3] where qs[qt: 0..3] = qa qw[qt-1] + NAME[qt], qs[0] = 1, "
        "qw[qt: 0..3] = qs[qt-1] - NAME[qt], qw[0] = 2\nqr = qf(2)", "qr"),
    "selection": ("NAME = 0.1\nqx = @[qu: [2]] +[qi: 0..1] (qu[qi] - NAME)^2\nqx via adam(NAME, 5)", "qx"),
    "chained-solvers": ("NAME = 0.1\nqx = @[qu: [2]] +[qi: 0..1] (qu[qi] - NAME)^2\n"
                        "qx via sgd(NAME, 5) >> adam(NAME, 5)", "qx"),
    "several-starts": ("NAME = 0.1\nqx = @[qu: [2]] +[qi: 0..1] (qu[qi] - NAME)^2\n"
                       "qx via adam(NAME, 5) seeds 0..1", "qx"),
    "constraints": ("NAME = 0.5\nqx = @[qu: [2]] (qu[0] - 1)^2 + (qu[1] - 2)^2 st qu[0] + qu[1] = NAME, "
                    "qu[0] qu[1] <= NAME", "qx"),
    "bounds": ("NAME = 0.5\nqx = @[qu: [2]] (qu[0] - 1)^2 + (qu[1] - 2)^2 st qu <= NAME", "qx"),
    "game": ("NAME = 0.1\nqx = @[qu: [1]] ^[qw: [1]] qu[0]^2 + NAME qu[0] qw[0] - qw[0]^2 + NAME qu[0]\n"
             "qx via gda(NAME, 20)", "qx"),
    "a-function-to-find": ("NAME = 1\nqg = @[qu: 0..1 -> R] int[qy: 0..1] (qu(qy) - NAME qy)^2\nqr = qg(0.5)", "qr"),
    "iterated-selection": ("NAME = 0.5\nqx[qk] = @[qu: [2]] ||qu - NAME qx[qk-1] - 1||^2\nqx[0] = zeros(2)\n"
                           "qx via adam(NAME, 5) iterations 3", "qx"),
    "iterated-by-a-rule": ("NAME = 0.5\nqstep(qu, qg) = qu - 0.1 NAME qg\n"
                           "qx[qk] = @[qu: [2]] ||qu - NAME qx[qk-1] - 1||^2\nqx[0] = zeros(2)\n"
                           "qx via rule(qstep) steps 5 iterations 3", "qx"),
    "module": ("NAME = 0.5\nqlin(qn) ? qW[qn] = \\qa. NAME qW . qa\nqnet = qlin(2)\n"
               "qx = @ E[(qa, qb) ~ data([[1, 2], [3, 4]], [1, 2])] (NAME qnet(qa) - qb)^2\n"
               "qx via adam(NAME, 5)", "qx"),
    "density": ("NAME = 0.5\nqr = log(N(NAME, 1))(2) + NAME", "qr"),
    "expectation-over-data": ("NAME = [[1, 2], [3, 4]]\nqr = E[qa ~ data(NAME)] (+[qi] qa[qi]^2) + NAME[0, 0]", "qr"),
    "the-variable-solved-for": ("qx = @[NAME: [2]] (NAME[0] - 1)^2 + (NAME[1] - 2)^2 st NAME[0] + NAME[1] <= 1", "qx"),
}


def answer(code, read):
    scope = {"__name__": "compiled"}
    exec(compile(code, "compiled", "exec"), scope)
    v = getattr(scope["program"](), read)
    v = v() if callable(v) else v
    return np.concatenate([np.ravel(np.asarray(leaf, dtype=float)) for leaf in jax.tree.leaves(v)])


def names_in(code):
    """The names program() binds, and those of the prelude and Python it calls."""
    body = next(n for n in ast.parse(code).body
                if isinstance(n, ast.FunctionDef) and n.name == "program")
    # sel's own definitions (lap, clamp, ...) are sel code, and shadowed as such
    body.body = [n for n in body.body if getattr(n, "name", None) not in LIBRARY]
    names = set()
    for n in ast.walk(body):
        if isinstance(n, ast.Name):
            names.add(n.id)
        elif isinstance(n, ast.arg):
            names.add(n.arg)
        elif isinstance(n, ast.FunctionDef):
            names.add(n.name)
    return names


@pytest.mark.parametrize("which", PROGRAMS)
def test_no_generated_name_can_be_a_programs(which):
    source = PROGRAMS[which][0].replace("NAME", PLAIN)
    code = compile_source(source, strict=True)
    own = set(re.findall(r"[A-Za-z][A-Za-z_0-9]*", source))
    own |= {m for n in own for m in made(n)}        # refused by name, below
    renames = Compiler(source).py
    loose = sorted(n for n in names_in(code) - own - LIBRARY
                   if re.fullmatch(r"[A-Za-z]\w*", n) and renames(n) == n)
    assert not loose, f"a program may have a variable called {', '.join(loose)}"


@pytest.mark.parametrize("which, name", [
    ("recurrence", "v"), ("recurrence", "value"), ("recurrence", "value_rest"),
    ("coupled-recurrences", "carry"), ("chained-solvers", "info"), ("several-starts", "s"),
    ("several-starts", "k"), ("bounds", "float"), ("game", "x"), ("iterated-selection", "v"),
    ("iterated-selection", "x"), ("iterated-by-a-rule", "shape"), ("module", "p"),
    ("the-variable-solved-for", "f")])
def test_the_answer_does_not_depend_on_the_name(which, name):
    source, read = PROGRAMS[which]
    want, got = (answer(compile_source(source.replace("NAME", n), strict=True), read)
                 for n in (PLAIN, name))
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("name", ["v", "value", "k", "s", "f", "x", "info", "float", "ns"])
def test_data_too(name):
    source = "qs[qt: 0..3] = qs[qt-1] + NAME[qt]\nqs[0] = 1\nqx = @[qu: R] (qu - NAME[1])^2\nqx via adam(0.1, 5)"
    want = None
    for n in (PLAIN, name):
        values = {n: np.array([1.0, 2.0, 3.0, 4.0])}
        scope = {"__name__": "compiled"}
        exec(compile_source(source.replace("NAME", n), data=values, strict=True), scope)
        ns = scope["program"](**values)
        got = np.append(ns.qs(), ns.qx())
        want = got if want is None else want
        np.testing.assert_array_equal(got, want)


def test_a_definition_named_like_a_function_of_a_selections_is_refused():
    """qx compiles to qx_solve, qx_init and qx_objective; the last one defined
    used to win, so the solve could start from the program's own qx_init."""
    source = "qx = @[qu: R] (qu - 1)^2\nqx_init = 3\n"
    with pytest.raises(CompileError, match="has a 'qx_init' of its own; rename one of them"):
        compile_source(source, strict=True)
    scope = {"__name__": "compiled"}
    exec(compile_source(source), scope)
    ns = scope["program"]()
    assert float(ns.qx_init()) == 3
    with pytest.raises(NotImplementedError, match="rename one of them"):
        ns.qx_solve()
