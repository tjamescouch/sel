"""Round-trip fuzzing: random trees -> print -> parse must give the same tree.

The generator builds trees the parser could produce, then checks that the
printer adds exactly enough parentheses, in both ASCII and Unicode. This is
what catches precedence and right-extension bugs in the printer.
"""
import random

import pytest

from sel import nodes as N
from sel import parse, parse_expr, to_ascii, to_unicode

NAMES = ["x", "y", "w", "f", "g", "a", "b", "theta", "mu", "t", "inf"]
BINOPS = [">>", "&", "and", "or", "=", "<", "<=", "..", "+", "-", "*", "/", ".", "^", "**"]
KINDS = ["argmin", "argmax", "min", "max", "soft", "sum", "prod", "grad", "E", "int", "all", "any"]


def name(r):
    return r.choice(NAMES)


def atom(r):
    c = r.random()
    if c < 0.55:
        return N.Name(name(r))
    if c < 0.8:
        return N.Num(r.choice(["0", "1", "2", "10", "1e-3", "0.5"]))
    return N.Param(name(r))


def bind(r, d):
    c = r.randrange(5)
    if c == 0:
        return N.BindVar(name(r))
    if c == 1:
        t = r.choice([N.TBase("R"), N.TBase("R", (N.Name("n"),)),
                      N.TShape((N.Name("k"), N.Num("2"))),
                      N.TFun(N.TBase("R"), N.TBase("R")),
                      N.TFun(N.TTuple(tuple([N.TBase("R")] * r.randrange(2, 5))),
                             N.TBase("R"))])
        return N.BindType(name(r), t)
    if c == 2:
        return N.BindIn(name(r), N.BinOp("..", N.Num("0"), N.Num("10")))
    if c == 3:
        return N.BindRel(name(r), r.choice([">=", "<", "="]), expr(r, d - 1))
    if r.random() < 0.5:
        return N.BindDraw((name(r), name(r)), expr(r, d - 1), True)
    return N.BindDraw((name(r),), expr(r, d - 1), False)


def expr(r, d):
    if d <= 0 or r.random() < 0.2:
        return atom(r)
    c = r.randrange(15)
    sub = lambda: expr(r, d - 1)
    if c <= 2:
        return N.BinOp(r.choice(BINOPS), sub(), sub())
    if c == 3:
        return N.Neg(sub())
    if c == 4:
        return N.Not(sub())
    if c <= 6:
        return N.App(sub(), sub())
    if c == 7:
        return N.Call(sub(), tuple(sub() for _ in range(r.randrange(3))))
    if c == 8:
        return N.Index(sub(), tuple(sub() for _ in range(1 + r.randrange(2))))
    if c == 9:
        return N.Deriv(sub())
    if c == 10:
        return N.Norm(sub(), r.choice([None, None, "1", "2"]))
    if c == 11:
        k = r.choice([0, 2, 3])
        return N.Tup(tuple(sub() for _ in range(k)))
    if c == 12:
        return N.Lambda(tuple(name(r) for _ in range(1 + r.randrange(2))), sub())
    kind = r.choice(KINDS)
    if kind in ("argmin", "argmax") and r.random() < 0.3:
        return N.Binder(kind, (), sub(), bare=True)
    binds = tuple(bind(r, d) for _ in range(1 + r.randrange(3)))
    temp = sub() if r.random() < 0.15 else None
    cons = ()
    if kind in N.SELECTION_KINDS and r.random() < 0.35:
        cons = tuple(sub() for _ in range(1 + r.randrange(2)))
    return N.Binder(kind, binds, sub(), temp, cons)


def _check(tree, printer):
    text = printer(tree)
    try:
        back = parse_expr(text)
    except Exception as err:  # pragma: no cover - reported below
        pytest.fail(f"printed form does not parse:\n{text}\n{err}\ntree: {tree}")
    assert back == tree, f"round trip changed the tree:\n{text}\n{tree}\n{back}"


@pytest.mark.parametrize("seed", range(40))
def test_random_round_trips(seed):
    r = random.Random(seed)
    for _ in range(250):
        tree = expr(r, 5)
        _check(tree, to_ascii)
        _check(tree, to_unicode)


def test_statement_round_trips():
    r = random.Random(7)
    for _ in range(500):
        body = expr(r, 4)
        where = (N.Def("s", None, (N.Num("0"),), expr(r, 3)),
                 N.Def("q", ("a",), None, expr(r, 3)))
        stmts = [N.Def("v", ("x", "y"), None, body, where if r.random() < 0.5 else ()),
                 N.Module("m", ("n",), (N.Decl("W", (N.Name("n"), N.Name("n"))),), body)]
        for printer in (to_ascii, to_unicode):
            text = printer(stmts)
            assert parse(text) == stmts, text
