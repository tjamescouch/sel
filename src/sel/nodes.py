"""Syntax tree for the Selection Calculus surface language.

Every node is a frozen dataclass, so trees compare by value. That is what the
round-trip tests rely on: parse(print(tree)) == tree.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------- expressions

@dataclass(frozen=True)
class Name:
    id: str


@dataclass(frozen=True)
class Num:
    text: str                      # kept as written: "1e-3", "784"


@dataclass(frozen=True)
class Str:
    """A string literal; used for file paths and options: text("corpus.txt")."""
    value: str


@dataclass(frozen=True)
class Param:
    """A decision variable written inline: ?w"""
    name: str


@dataclass(frozen=True)
class Tup:
    items: tuple                   # 0 or >= 2 items; (e) is just e


@dataclass(frozen=True)
class Vec:
    """An inline tensor literal: [1, 2, 3] or [[1, 2], [3, 4]]."""
    items: tuple


@dataclass(frozen=True)
class Norm:
    expr: object
    sub: Optional[str] = None      # ||x||_1 -> "1"


@dataclass(frozen=True)
class BinOp:
    op: str                        # + - * / ^ ** . .. >> & and or = != < <= > >=
    left: object
    right: object


@dataclass(frozen=True)
class Neg:
    expr: object


@dataclass(frozen=True)
class Not:
    expr: object


@dataclass(frozen=True)
class App:
    """Juxtaposition: f x, W x, 2 W."""
    fn: object
    arg: object


@dataclass(frozen=True)
class Call:
    """Glued call: f(x, y)."""
    fn: object
    args: tuple


@dataclass(frozen=True)
class Index:
    base: object
    args: tuple


@dataclass(frozen=True)
class All:
    """A ':' in an index list: the whole axis (u[1..N-1, :])."""


@dataclass(frozen=True)
class Deriv:
    """Postfix derivative: u'"""
    expr: object


@dataclass(frozen=True)
class Lambda:
    params: tuple
    body: object


@dataclass(frozen=True)
class Binder:
    """Every OP[binders] body form.

    kind: argmin argmax min max soft sum prod grad E int all any
    bare: True for `@ body` / `@+ body` with no bracket.
    """
    kind: str
    binds: tuple
    body: object
    temp: object = None            # %[x; t]
    constraints: tuple = ()        # ... st c1, c2
    bare: bool = False


SELECTION_KINDS = frozenset({"argmin", "argmax", "min", "max", "soft"})


# ---------------------------------------------------------------- binders

@dataclass(frozen=True)
class BindVar:
    name: str


@dataclass(frozen=True)
class BindType:
    name: str
    type: object


@dataclass(frozen=True)
class BindIn:
    """t: 0..10"""
    name: str
    domain: object


@dataclass(frozen=True)
class BindRel:
    """l >= 0, or with a shape: p: [3] >= 0"""
    name: str
    op: str
    expr: object
    type: object = None


@dataclass(frozen=True)
class BindDraw:
    """x ~ D, (x, y) ~ D"""
    names: tuple
    dist: object
    tupled: bool = False


# ---------------------------------------------------------------- types

@dataclass(frozen=True)
class TBase:
    name: str                      # R Z B
    shape: Optional[tuple] = None


@dataclass(frozen=True)
class TShape:
    shape: tuple                   # [k, d] means R[k, d]


@dataclass(frozen=True)
class TGeneric:
    name: str                      # Data[(R[n], R)]
    args: tuple


@dataclass(frozen=True)
class TTuple:
    items: tuple


def is_range(e) -> bool:
    """a..b, which in the place of a type is the domain of a function unknown."""
    return isinstance(e, BinOp) and e.op == ".."


@dataclass(frozen=True)
class TFun:
    arg: object
    res: object


# ---------------------------------------------------------------- statements

@dataclass(frozen=True)
class Def:
    name: str
    params: Optional[tuple]        # None: no parentheses
    index: Optional[tuple]         # None: no [i, j]; items are expressions (s[0])
    body: object
    where: tuple = ()


@dataclass(frozen=True)
class Decl:
    name: str
    shape: tuple


@dataclass(frozen=True)
class Module:
    name: str
    params: tuple
    decls: tuple
    body: object
    where: tuple = ()


@dataclass(frozen=True)
class TypeDecl:
    name: str
    type: object


@dataclass(frozen=True)
class Option:
    key: str
    target: Optional[str]
    value: object


@dataclass(frozen=True)
class Strategy:
    target: str
    solver: object
    options: tuple = ()


@dataclass(frozen=True)
class ExprStmt:
    expr: object
