"""Printer: syntax tree back to source, in ASCII or Unicode.

The printer inserts the fewest parentheses that make the output re-parse to
the same tree. Two things besides ordinary precedence need care:

  * Binders and lambdas extend to the right. Each subexpression is printed
    knowing the binding power of whatever follows it (`follow`); a binder is
    wrapped only when its body would swallow that follower.
  * Inside a norm, a juxtaposed operand that starts with `||` would be read as
    the closing bar, so it is wrapped.

Both outputs re-parse: the Unicode form uses only symbols the lexer accepts
(Σ 𝔼 ∇ ∫ ‖ λ ≤ ≥ ∼ → ℝ, Greek names, argmin / min[ ... word forms).
"""
from __future__ import annotations

from . import nodes as N
from .lexer import GREEK
from .parser import BINARY, LOGIC, body_bp

ST = -1          # sentinel: a `st` follows
COMMA = -2       # sentinel: a `,` follows inside a list (a constraint list would eat it)

ASCII_BINDER = {"argmin": "@", "argmax": "@+", "min": "_", "max": "^", "soft": "%",
                "sum": "+", "prod": "*", "grad": "'", "E": "E", "int": "int",
                "all": "all", "any": "any", "lse": "lse"}
UNICODE_BINDER = {"argmin": "argmin", "argmax": "argmax", "min": "min", "max": "max",
                  "soft": "softmin", "sum": "Σ", "prod": "∏", "grad": "∇", "E": "𝔼",
                  "int": "∫", "all": "∀", "any": "∃", "lse": "lse"}
UNICODE_OPS = {"<=": "≤", ">=": "≥", "!=": "≠", ".": "·", "->": "→", "~": "∼"}
UNICODE_TYPES = {"R": "ℝ", "Z": "ℤ", "B": "𝔹"}
NO_SPACE_OPS = frozenset({"^", ".."})


class Printer:
    def __init__(self, unicode: bool = False):
        self.u = unicode

    # ---------------------------------------------------------------- helpers

    def name(self, s: str) -> str:
        if self.u:
            if s in GREEK:
                return GREEK[s]
            if s == "inf":
                return "∞"
        return s

    def op(self, o: str) -> str:
        return UNICODE_OPS.get(o, o) if self.u else o

    @staticmethod
    def level(e) -> int:
        if isinstance(e, N.BinOp):
            return BINARY.get(e.op) or LOGIC[e.op]
        if isinstance(e, N.Neg):
            return 60
        if isinstance(e, N.Not):
            return 34
        if isinstance(e, N.App):
            return 70
        if isinstance(e, (N.Call, N.Index, N.Deriv)):
            return 90
        if isinstance(e, (N.Lambda, N.Binder)):
            return 5
        return 100

    def items(self, seq) -> str:
        """Comma-separated expressions; all but the last are followed by a comma."""
        last = len(seq) - 1
        return ", ".join(self.ex(x, 0, COMMA if k < last else 0) for k, x in enumerate(seq))

    @staticmethod
    def needs_wrap(e, follow: float) -> bool:
        """Would this right-extending node swallow what follows it?"""
        if isinstance(e, N.Lambda):
            return follow > 0
        if e.constraints:
            return follow > 0 or follow in (ST, COMMA)
        return follow > body_bp(e.kind) or (follow == ST and e.kind in N.SELECTION_KINDS)

    # ---------------------------------------------------------------- expressions

    def ex(self, e, min_level: int = 0, follow: float = 0, norm: int = 0) -> str:
        if isinstance(e, (N.Lambda, N.Binder)):
            if self.needs_wrap(e, follow):
                return "(" + self.render(e, 0, 0) + ")"
            return self.render(e, follow, norm)
        if self.level(e) < min_level:
            return "(" + self.render(e, 0, 0) + ")"
        return self.render(e, follow, norm)

    def render(self, e, follow: float, norm: int) -> str:
        if isinstance(e, N.Name):
            return self.name(e.id)
        if isinstance(e, N.Num):
            return e.text
        if isinstance(e, N.Str):
            return '"' + e.value.replace("\\", "\\\\").replace('"', '\\"') + '"'
        if isinstance(e, N.Param):
            return "?" + self.name(e.name)
        if isinstance(e, N.Tup):
            return "(" + self.items(e.items) + ")"
        if isinstance(e, N.Vec):
            return "[" + self.items(e.items) + "]"
        if isinstance(e, N.Norm):
            bar = "‖" if self.u else "||"
            s = bar + self.ex(e.expr, 0, 0, norm + 1) + bar
            return s + ("_" + e.sub if e.sub else "")
        if isinstance(e, N.BinOp):
            return self.binop(e, follow, norm)
        if isinstance(e, N.Neg):
            return "-" + self.ex(e.expr, 61, follow, norm)
        if isinstance(e, N.Not):
            return "not " + self.ex(e.expr, 35, follow, norm)
        if isinstance(e, N.App):
            left = self.ex(e.fn, 70, 70, norm)
            right = self.ex(e.arg, 71, follow, norm)
            if norm > 0 and right.startswith(("||", "‖")):
                right = "(" + self.render(e.arg, 0, 0) + ")"
            return left + " " + right
        if isinstance(e, N.Call):
            return self.ex(e.fn, 90, 90, norm) + "(" + self.items(e.args) + ")"
        if isinstance(e, N.Index):
            return self.ex(e.base, 90, 90, norm) + "[" + self.items(e.args) + "]"
        if isinstance(e, N.All):
            return ":"
        if isinstance(e, N.Deriv):
            return self.ex(e.expr, 90, 90, norm) + "'"
        if isinstance(e, N.Lambda):
            lam = "λ" if self.u else "\\"
            params = " ".join(self.name(p) for p in e.params)
            return f"{lam}{params}. " + self.ex(e.body, 0, follow, norm)
        if isinstance(e, N.Binder):
            return self.binder(e, follow, norm)
        raise TypeError(f"cannot print {e!r}")

    def binop(self, e: N.BinOp, follow: float, norm: int) -> str:
        lv = self.level(e)
        if e.op in ("^", "**"):
            left = self.ex(e.left, lv + 1, lv, norm)
            right = self.ex(e.right, lv, follow, norm)
        elif e.op in ("=", "!=", "<", "<=", ">", ">=", ".."):
            left = self.ex(e.left, lv + 1, lv, norm)
            right = self.ex(e.right, lv + 1, follow, norm)
        else:
            left = self.ex(e.left, lv, lv, norm)
            right = self.ex(e.right, lv + 1, follow, norm)
        op = self.op(e.op)
        if e.op in NO_SPACE_OPS:
            return left + op + right
        return f"{left} {op} {right}"

    def binder(self, e: N.Binder, follow: float, norm: int) -> str:
        table = UNICODE_BINDER if self.u else ASCII_BINDER
        opener = table[e.kind]
        if e.bare:
            head = opener + " "
        else:
            last = len(e.binds) - 1
            inside = ", ".join(self.bind(b, COMMA if k < last else 0)
                               for k, b in enumerate(e.binds))
            if e.temp is not None:
                inside += "; " + self.ex(e.temp)
            head = opener + "[" + inside + "] "
        body = self.ex(e.body, body_bp(e.kind) + 1, ST if e.constraints else follow, norm)
        if (e.kind in ("sum", "prod", "int", "min", "max", "soft", "lse")
                and isinstance(e.body, N.BinOp) and e.body.op in ("+", "-")):
            # an unparenthesized additive reduction body no longer parses
            body = "(" + body + ")"
        s = head + body
        if e.constraints:
            last = len(e.constraints) - 1
            parts = [self.ex(c, 0, COMMA if k < last else follow, norm)
                     for k, c in enumerate(e.constraints)]
            s += " st " + ", ".join(parts)
        return s

    def bind(self, b, follow: float = 0) -> str:
        if isinstance(b, N.BindVar):
            return self.name(b.name)
        if isinstance(b, N.BindType):
            return self.name(b.name) + ": " + self.type_(b.type)
        if isinstance(b, N.BindIn):
            return self.name(b.name) + ": " + self.ex(b.domain, 0, follow)
        if isinstance(b, N.BindRel):
            head = self.name(b.name) + (": " + self.type_(b.type) if b.type is not None else "")
            return f"{head} {self.op(b.op)} " + self.ex(b.expr, 0, follow)
        if isinstance(b, N.BindDraw):
            names = ", ".join(self.name(n) for n in b.names)
            pat = f"({names})" if b.tupled else names
            return f"{pat} {self.op('~')} " + self.ex(b.dist, 0, follow)
        raise TypeError(f"cannot print binder {b!r}")

    def type_(self, t) -> str:
        if isinstance(t, N.TBase):
            base = UNICODE_TYPES.get(t.name, t.name) if self.u else t.name
            return base + (self.shape(t.shape) if t.shape is not None else "")
        if isinstance(t, N.TShape):
            return self.shape(t.shape)
        if isinstance(t, N.TGeneric):
            return t.name + "[" + ", ".join(self.type_(a) for a in t.args) + "]"
        if isinstance(t, N.TTuple):
            return "(" + ", ".join(self.type_(a) for a in t.items) + ")"
        if isinstance(t, N.TFun):
            return self.type_(t.arg) + f" {self.op('->')} " + self.type_(t.res)
        if N.is_range(t):
            return self.ex(t)
        raise TypeError(f"cannot print type {t!r}")

    def shape(self, s: tuple) -> str:
        return "[" + self.items(s) + "]"

    # ---------------------------------------------------------------- statements

    def lhs(self, name, params, index) -> str:
        s = self.name(name)
        if params is not None:
            s += "(" + ", ".join(self.name(p) for p in params) + ")"
        if index is not None:
            s += "[" + ", ".join(self.bind(i) if isinstance(i, N.BindIn) else self.ex(i)
                                 for i in index) + "]"
        return s

    def where(self, defs: tuple) -> str:
        if not defs:
            return ""
        last = len(defs) - 1
        parts = [self.lhs(d.name, d.params, d.index) + " = "
                 + self.ex(d.body, 0, COMMA if k < last else 0)
                 for k, d in enumerate(defs)]
        return "\n    where " + "\n          ".join(parts) if all(
            not isinstance(d.body, (N.Binder, N.Lambda)) for d in defs) else "\n    where " + ", ".join(parts)

    def stmt(self, s) -> str:
        if isinstance(s, N.Def):
            return self.lhs(s.name, s.params, s.index) + " = " + self.ex(s.body) + self.where(s.where)
        if isinstance(s, N.Module):
            decls = ", ".join(self.name(d.name) + self.shape(d.shape) for d in s.decls)
            return (self.lhs(s.name, s.params, None) + " ? " + decls + " = "
                    + self.ex(s.body) + self.where(s.where))
        if isinstance(s, N.TypeDecl):
            return self.name(s.name) + " : " + self.type_(s.type)
        if isinstance(s, N.Strategy):
            out = f"{s.target} via " + self.ex(s.solver)
            for o in s.options:
                out += f" {o.key} " + (f"{o.target}: " if o.target else "") + self.ex(o.value)
            return out
        if isinstance(s, N.ExprStmt):
            return self.ex(s.expr)
        raise TypeError(f"cannot print statement {s!r}")

    def program(self, stmts: list) -> str:
        return "\n".join(self.stmt(s) for s in stmts)


def to_ascii(tree) -> str:
    p = Printer(unicode=False)
    return p.program(tree) if isinstance(tree, list) else p.ex(tree)


def to_unicode(tree) -> str:
    p = Printer(unicode=True)
    return p.program(tree) if isinstance(tree, list) else p.ex(tree)
