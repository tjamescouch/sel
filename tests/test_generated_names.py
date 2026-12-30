"""A program may name its variables anything sel allows. The compiler's code
needs names of its own, and none of them may stand in for the program's: a
variable `v` read by a recurrence once compiled to an UnboundLocalError.

Each program here uses a variable, NAME, where generated code is around it.
Every name that code introduces or calls must be one no program can have: it
starts with an underscore, or the compiler renames the program's own."""
import ast
import builtins
import keyword
import re
import warnings
import zlib

import jax
import numpy as np
import pytest

import sel
from sel import SelError, nodes
from sel.compiler import (BUILTINS, PRELUDE_NAMES, SPECIAL_CALLS, CompileError, Compiler,
                          compile_source, made)
from sel.evaluator import walk
from sel.lexer import KEYWORDS, WORD_OPS, LexError
from sel.parser import ParseError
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


# ---- names that are awkward for Python, or for the generated code --------------

def both(source, read, data=None):
    """What sel makes of `read`, and what the compiled program does."""
    want = sel.Program(source, data).eval(read)
    scope = {"__name__": "compiled"}
    exec(compile(compile_source(source, data, strict=True), "compiled", "exec"), scope)
    got = getattr(scope["program"](**(data or {})), read)
    got = got() if callable(got) else got
    return [np.concatenate([np.ravel(np.asarray(leaf, dtype=float)) for leaf in jax.tree.leaves(v)])
            for v in (want, got)]


@pytest.mark.parametrize("name", ["N", "top", "params", "cx", "lambda", "None", "seed", "xent"])
def test_a_name_and_its_renaming_stay_two(name):
    """N is N_ in the code, and the program had an N_ of its own: y was 55."""
    want, got = both(f"{name} = 3\n{name}_ = 5\n{name}__ = 7\ny = {name} + 10 {name}_ + 100 {name}__", "y")
    assert list(map(float, [*want, *got])) == [753, 753]
    for source in (f"f({name}, {name}_) = {name} + 10 {name}_\ny = f(3, 5)",
                   f"f = \\{name} {name}_. {name} + 10 {name}_\ny = f(3, 5)",
                   f"y = {name} + 10 {name}_ where {name} = 3, {name}_ = 5",
                   f"y = +[{name}: 3..3] +[{name}_: 5..5] ({name} + 10 {name}_)",
                   f"y = z[1, 2] where z[{name}: 0..1, {name}_: 0..2] = 3 {name} + 25 {name}_"):
        want, got = both(source, "y")
        assert float(want[0]) == float(got[0]) == 53, source


def test_both_answer_to_their_own_names():
    ns = {"__name__": "compiled"}
    exec(compile_source("top = 3\ntop_ = 5\nlambda = 7", strict=True), ns)
    ns = ns["program"]()
    assert (ns.top(), ns.top_(), ns.top__()) == (3, 5, 3)
    assert ns.lambda_() == getattr(ns, "lambda")() == 7


def test_a_selection_whose_name_the_code_uses():
    """top_solve was looked up under a name nothing had."""
    source = "top = @[x: R] (x - 2)^2\ntop__solve = 5\ny = top + 10 top__solve"
    np.testing.assert_allclose(*both(source, "y"), atol=1e-9)
    ns = {"__name__": "compiled"}
    exec(compile_source(source, strict=True), ns)
    ns = ns["program"]()
    assert abs(float(ns.top_solve()[0]["x"]) - 2) < 1e-6 and ns.top__solve() == 5


OWN = sorted(BUILTINS.keys() | SPECIAL_CALLS)


@pytest.mark.parametrize("names", [["min"], ["max"], ["len"], OWN], ids=["min", "max", "len", "all"])
def test_a_variable_may_have_a_built_in_functions_name(names):
    """--strict refused `min = 2`: "clamp: min is not a function". clamp is sel's
    own, and its min is too, whatever the program calls min."""
    values = "\n".join(f"{n} = {k}" for k, n in enumerate(names))
    want, got = both(f"{values}\ny = [{', '.join(n + ' + 1' for n in names)}]", "y")
    assert list(want) == list(got) == list(range(1, len(names) + 1))
    functions = "\n".join(f"{n}(a, b) = a + 10 b + {k}" for k, n in enumerate(names))
    want, got = both(f"{functions}\ny = [{', '.join(n + '(3, 5)' for n in names)}]", "y")
    assert list(want) == list(got) == list(range(53, 53 + len(names)))


def test_sels_own_definitions_keep_their_meaning():
    want, got = both("sin(x) = 7\nmod(a, b) = 7\nmin = 3\nlen = 3\n"
                     "y = [tan(0.5), rngunit(196608), clamp(5, 0, 1), cumsum([1, 2])[1]]", "y")
    np.testing.assert_allclose(got, want, rtol=1e-15)
    np.testing.assert_allclose(want, [np.tan(0.5), 3 / 65536, 1, 3], rtol=1e-12)


def test_an_index_may_have_a_functions_name():
    """`outer` is one of sel's own, and `_[outer]` was taken for a choice of it."""
    for source in ("v = [3, 1, 2]\ny = _[outer] v[outer]", "v = [3, 1, 2]\nf(x) = 2 x\ny = _[f] v[f]"):
        want, got = both(source, "y")
        assert float(want[0]) == float(got[0]) == 1


def test_a_definition_and_a_data_name_stay_two():
    data = {"top_": np.array(5.0)}
    want, got = both("top = 3\ny = top + 10 top_", "y", data)
    assert float(want[0]) == float(got[0]) == 53


def test_sels_own_definitions_read_only_built_in_functions():
    """so none of them can lose what it reads when a program redefines it."""
    for d in prelude_stmts():
        assert not {n.id for n in walk(d.body) if isinstance(n, nodes.Name)} & LIBRARY


@pytest.mark.parametrize("one, two", [("a", "a1"), ("a1", "a"), ("a", "a_"), ("a", "b")])
def test_instances_of_modules_stay_apart(one, two):
    """The eleventh a and the first a1 were both a10, and shared their weights."""
    def source(one, two):
        nets = "\n".join(f"n{i} = {one}(1)" for i in range(11))
        return (f"{one}(k) ? W[1, k] = \\x. W x\n{two}(k) ? W[1, k] = \\x. W x\n{nets}\nm = {two}(1)\n"
                "y = [n10([1])[0], m([1])[0], n1([1])[0]]\n")
    want, got = (answer(compile_source(source(*names), strict=True), "y") for names in (("p", "q"), (one, two)))
    np.testing.assert_array_equal(got, want)
    assert len(set(want)) == 3
    # an unknown is kept in the same dictionary as the modules' parameters
    labels = Compiler(source(one, two) + "x = @[a10: R] (a10 - 1)^2").labels.values()
    assert not {f"{label}{i}" for label in labels for i in range(11)} & {"a10"}


# Programs whose every name starts with q; the test below gives them others.
RENAMED = {k: v for k, v in PROGRAMS.items() if k != "module"} | {
    "functions": ("qa = 2\nqf(qb, qc) = qa qb + qd(qc) where qd(qe) = qe^2 - qb\nqr = qf(3, 5)", "qr"),
    "lambdas": ("qg = \\qa qb. qa - 2 qb\nqr = qg(3, 5) + (\\qa. 7 qa)(2)", "qr"),
    "sums": ("qA = [[1, 2], [3, 4]]\nqv = [5, 7]\nqr[qi] = qA[qi, qj] qv[qj] - qv[qi]", "qr"),
    "nested-binders": ("qA = [[1, 2], [3, 4]]\nqr = +[qi] ^[qj] (qA[qi, qj] - _[qk] qA[qk, qi])", "qr"),
    "soft-choice": ("qv = [1, 2, 4]\nqp = %[qi] -qv[qi]\nqr = E[qk ~ qp] qv[qk]", "qr"),
    "integrals": ("qa = 2\nqr = (int[qx: 0..1, qy: 0..qa] (qx qy + qa)) + int[qx: 0..qa] qx^2", "qr"),
    "gradient": ("qa = 3\nqh(qx) = '[qx] (qa qx^2 + qx)\nqr = qh(2)", "qr"),
    "sels-own": ("qa = [0.2, 0.7]\nqr = tan(qa[0]) + clamp(qa[1], 0, 0.5) + cumsum(qa)[1]", "qr"),
    "slices": ("qA = [[1, 2], [3, 4]]\nqi = 1\nqr = qA[:, qi] + qA[0..1, 0]", "qr"),
    "where-in-any-order": ("qr = qa + qb where qa = 2 qb, qb = qc + 1, qc = 3", "qr"),
    "constraint-per-index": ("qc = [1, 2]\nqx = @[qu: [2]] ||qu||^2 st qu[qi] >= qw[qi] where qw[qi] = 2 qc[qi]", "qx"),
    "nested-selection": ("qg(qa) = @[qz: [2]] (qz[0] - qa)^2 + (qz[1] - qb)^2 where qb = 2 qa\nqr = qg(0.5)", "qr"),
    "random-draws": ("qv = [1, 2, 4]\nqf(qa) = draw(%[qi] -(qa qv[qi]), 5)\nqr = qf(0.1) + 10 qf(0.2)", "qr"),
    "noise": ("qs = 0.5\nqr = E[qe ~ N(0, qs)] (qe + qs)^2", "qr"),
    "an-untrained-module": ("qlin(qn, qm) ? qW[qm, qn], qb[qm] = \\qa. qW qa + qb + qc where qc = 3\n"
                            "qnet = qlin(2, 2)\nqr = qnet([1, 2])", "qr"),
}
TRIALS = 3            # per program; 60 of each passed when this was written
# what a constrained solve finishes on differs by this much
TOLERANCE = {"constraints": 1e-6, "bounds": 1e-6, "the-variable-solved-for": 1e-6, "constraint-per-index": 1e-6}

WORDS = sorted((set(keyword.kwlist) | PRELUDE_NAMES | LIBRARY | BUILTINS.keys() | SPECIAL_CALLS
                | set(dir(builtins)) | {"os", "slice", "ns", "self", "pi", "inf", "v", "x", "f", "carry", "rest",
                                        "step", "c0", "v1", "carry0", "lin0", "Namespace"}
                ) - KEYWORDS - WORD_OPS.keys() - {"E"})
WORDS = [w for w in WORDS if re.fullmatch("[A-Za-z][A-Za-z0-9_]*", w)]


def awkward(source, rng):
    """source with each of its names replaced by a different awkward one."""
    names, given = sorted(set(re.findall(r"\bq\w+", source))), {}
    # few words and many underscores, so that names often differ by one
    words = [WORDS[i] for i in rng.choice(len(WORDS), size=1 + len(names) // 2, replace=False)]
    words += [m for w in words[:1] for m in made(w)] if rng.random() < 0.3 else []
    for n in names:
        while True:
            new = words[rng.integers(len(words))] + "_" * rng.integers(3)
            if new not in given.values():
                break
        given[n] = new
    return re.sub(r"\bq\w+", lambda m: given[m.group()], source), given


@pytest.mark.parametrize("which", RENAMED)
def test_awkward_names_change_nothing(which):
    source, read = RENAMED[which]
    rng, compared = np.random.default_rng(zlib.crc32(which.encode())), 0
    for _ in range(40):
        renamed, given = awkward(source, rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                want = sel.Program(renamed).eval(given[read])
            except (SelError, ParseError, LexError, TypeError):
                continue            # to sel itself this name means something else here
            try:
                code = compile_source(renamed, strict=True)
            except CompileError as e:
                assert "rename one of them" in str(e), f"{renamed}\n{e}"
                continue
            scope = {"__name__": "compiled"}
            exec(compile(code, "compiled", "exec"), scope)
            got = getattr(scope["program"](), given[read])
            got = got() if callable(got) else got
        np.testing.assert_allclose(np.asarray(got, dtype=float), np.asarray(want, dtype=float), rtol=1e-12,
                                   atol=TOLERANCE.get(which, 1e-9), err_msg=renamed)
        compared += 1
        if compared == TRIALS:
            break
    assert compared == TRIALS
