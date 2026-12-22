"""Pratt parser for the Selection Calculus surface language.

Every token is read in one of two positions:

  prefix (nud)  - it starts an expression
  infix  (led)  - it follows a complete expression

The awkward parts of the syntax are all resolved by that position:

  token           prefix                     infix
  ----------      -------------------------  ---------------------------------
  ||              open a norm                close the innermost open norm, or
                                             (none open) start a juxtaposed norm
  -               unary minus                subtraction -- except spaced-then-
                                             glued (`f -x`), which is a
                                             juxtaposed negated operand f (-x);
                                             `a - b` and `a-b` stay subtraction
  +[ *[ ^[ _[ %[  sum/prod/max/min/soft      juxtaposition with that binder
  '               gradient binder '[x]       postfix derivative (when glued)
  ( with space    group / tuple              juxtaposition
  ( glued         group / tuple              call
  name, number    atom                       juxtaposition (application)

Binding powers (higher binds tighter):
   10 >>      20 &      30 or     32 and    34 not (prefix)
   40 = != < <= > >=   (non-associative)    45 ..
   50 + -     60 * /    65 .      70 juxtaposition
   80 ^ ** (right)      90 postfix ' [ ] ( )

Binder bodies are parsed at 49: they take in + and -, and stop at
comparisons, `..`, `>>`, `,`, `st` and closing brackets. The exception is
`all` and `any`, whose bodies are parsed at 39 so that they take in the
comparison -- `all[i] y[i] > 0` means all[i] (y[i] > 0), which is what a
quantifier body almost always is. Lambda bodies are parsed at 0. Selection
binders (argmin, argmax, min, max, soft) accept a trailing `st c1, c2`.
"""
from __future__ import annotations

import warnings

from . import nodes as N
from .lexer import Token, format_error, tokenize


class SelWarning(Warning):
    """A construct that parses but probably does not mean what it looks like."""


def _mentions_name(e, names: frozenset) -> bool:
    if isinstance(e, N.Name):
        return e.id in names
    if hasattr(e, "__dataclass_fields__"):
        for f in e.__dataclass_fields__:
            v = getattr(e, f)
            for x in (v if isinstance(v, tuple) else (v,)):
                if hasattr(x, "__dataclass_fields__") and _mentions_name(x, names):
                    return True
    return False


def _additive_terms(e, out: list):
    if isinstance(e, N.BinOp) and e.op in ("+", "-"):
        _additive_terms(e.left, out)
        _additive_terms(e.right, out)
    else:
        out.append(e)


class ParseError(Exception):
    def __init__(self, msg: str, tok: Token, src_lines: list[str]):
        super().__init__(msg)
        self.msg, self.tok = msg, tok
        self.src_line = src_lines[tok.line - 1] if 0 < tok.line <= len(src_lines) else ""

    def __str__(self) -> str:
        return format_error(self.msg, self.tok.line, self.tok.col, self.src_line)


OP_BINDERS = {"@": "argmin", "@+": "argmax", "_": "min", "^": "max", "%": "soft",
              "%-": "softmax", "+": "sum", "*": "prod", "'": "grad"}
KW_BINDERS = frozenset({"int", "all", "any"})
BINARY = {">>": 10, "&": 20, "=": 40, "!=": 40, "<": 40, "<=": 40, ">": 40,
          ">=": 40, "..": 45, "+": 50, "-": 50, "*": 60, "/": 60, ".": 65,
          "^": 80, "**": 80}
LOGIC = {"or": 30, "and": 32}
NONASSOC = frozenset({"=", "!=", "<", "<=", ">", ">=", ".."})
RELOPS = frozenset({"=", "!=", "<", "<=", ">", ">="})
RIGHT_ASSOC = frozenset({"^", "**"})
TYPE_NAMES = frozenset({"R", "Z", "B"})

NOT_BP = 34
BODY_BP = 49
QUANT_BODY_BP = 39       # all / any bodies take in comparisons
NEG_BP = 60
JUXT_BP = 70
POSTFIX_BP = 90


def body_bp(kind: str) -> int:
    """How far a binder's body extends: quantifiers swallow comparisons."""
    return QUANT_BODY_BP if kind in ("all", "any") else BODY_BP


class Parser:
    def __init__(self, src: str):
        self.src_lines = src.split("\n")
        self.toks = tokenize(src)
        self.i = 0
        self.norm = 0            # how many norms are open at this nesting level
        self._greedy_bodies: set = set()  # ids of bodies a greedy binder swallowed (F58)
        self._red_body_starts: list = []  # body starts of enclosing sum/prod/int (F78)
        self.in_where = False    # inside a where block, a new line "name = ..." starts a new definition
        self.in_exponent = False  # parsing the right side of ^: a prefix minus binds tight,
                                  # so 10^-3 x means (10^-3) x, as 10^3 x means (10^3) x

    # -------------------------------------------------------------- utilities

    def peek(self, k: int = 0) -> Token:
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def prev(self) -> Token:
        return self.toks[self.i - 1]

    def advance(self) -> Token:
        t = self.toks[self.i]
        if t.kind != "EOF":
            self.i += 1
        return t

    def error(self, msg: str, tok: Token | None = None) -> ParseError:
        tok = tok or self.peek()
        if tok.kind in ("EOF", "NEWLINE") and self.i > 0:
            # Point just past the last real token rather than at an empty line.
            last = self.toks[self.i - 1]
            tok = Token(tok.kind, tok.value, last.line, last.end, 0)
        return ParseError(msg, tok, self.src_lines)

    def expect_op(self, v: str, what: str | None = None) -> Token:
        t = self.peek()
        if not t.is_op(v):
            raise self.error(f"expected '{v}'{' ' + what if what else ''}, found {t.describe()}")
        return self.advance()

    def expect_name(self) -> str:
        t = self.peek()
        if t.kind != "NAME":
            raise self.error(f"expected a name, found {t.describe()}")
        return self.advance().value

    def delimited(self, fn):
        """Brackets start a fresh norm context: `||a (||b||)||` works.
        They end an exponent context too: 10^(-3 x) reads normally."""
        saved, self.norm = self.norm, 0
        saved_exp, self.in_exponent = self.in_exponent, False
        try:
            return fn()
        finally:
            self.norm = saved
            self.in_exponent = saved_exp

    def binder_kind(self, k: int = 0) -> str | None:
        t, nxt = self.peek(k), self.peek(k + 1)
        glued = t.glued_next and nxt.is_op("[")
        if t.kind == "OP":
            if t.value in ("@", "@+"):
                return OP_BINDERS[t.value]
            if t.value in OP_BINDERS and glued:
                return OP_BINDERS[t.value]
        elif t.kind == "KW" and t.value in KW_BINDERS and glued:
            return t.value
        elif t.kind == "NAME" and glued and t.value in ("E", "lse", "logsumexp"):
            return "E" if t.value == "E" else "lse"
        return None

    # -------------------------------------------------------------- program

    def program(self) -> list:
        stmts = []
        while True:
            while self.peek().kind == "NEWLINE":
                self.advance()
            if self.peek().kind == "EOF":
                return stmts
            stmts.append(self.statement())
            t = self.peek()
            if t.kind not in ("NEWLINE", "EOF"):
                if t.is_op("%"):
                    raise self.error("'%' is the softmin binder; for a remainder "
                                     "use mod(x, n)")
                raise self.error(f"unexpected {t.describe()}; expected end of statement")

    def statement(self):
        t = self.peek()
        if t.kind == "NAME" and self.peek(1).is_kw("via"):
            return self.strategy()
        if t.kind == "NAME" and t.value != "E" and self.peek(1).is_op(":"):
            name = self.advance().value
            self.advance()
            return N.TypeDecl(name, self.type_())

        start = self.i
        lhs = self.try_lhs()
        if lhs is not None and self.peek().is_op("=", "?"):
            name, params, index = lhs
            if self.peek().is_op("?"):
                if params is None or index is not None:
                    raise self.error("a module needs a parameter list: name(args) ? W[m, n] = ...")
                self.advance()
                decls = self.decls()
                self.expect_op("=", "after the module's parameters")
                body = self.expr(0)
                return N.Module(name, params, decls, body, self.where())
            self.advance()
            body = self.expr(0)
            return N.Def(name, params, index, body, self.where())
        self.i = start
        return N.ExprStmt(self.expr(0))

    def try_lhs(self):
        """name, name(a, b), name[i], name(a)[i] -- or None, without consuming."""
        t = self.peek()
        if t.kind != "NAME" or t.value == "E":
            return None
        save = self.i
        self.advance()
        params = index = None
        if self.peek().is_op("(") and t.glued_next:
            params = self.name_list(")")
            if params is None:
                self.i = save
                return None
        if self.peek().is_op("[") and self.prev().glued_next:
            # Indices are usually names (y[i]) but base cases use values (s[0])
            # and a recurrence may give its range explicitly (e[t: 0..T]).
            self.advance()
            try:
                index = self.delimited(self.index_items)
            except ParseError:
                self.i = save
                return None
        return t.value, params, index

    def index_items(self) -> tuple:
        """Index items on a definition's left side; consumes the closing ']'."""
        if self.peek().is_op("]"):
            self.advance()
            return ()
        items = [self.index_item()]
        while self.peek().is_op(","):
            self.advance()
            items.append(self.index_item())
        self.expect_op("]")
        return tuple(items)

    def index_item(self):
        if self.peek().kind == "NAME" and self.peek(1).is_op(":"):
            name = self.advance().value
            self.advance()
            return N.BindIn(name, self.expr(0))
        return self.expr(0)

    def name_list(self, close: str):
        self.advance()
        if self.peek().is_op(close):
            self.advance()
            return ()
        names = []
        while True:
            if self.peek().kind != "NAME":
                return None
            names.append(self.advance().value)
            if self.peek().is_op(","):
                self.advance()
                continue
            if self.peek().is_op(close):
                self.advance()
                return tuple(names)
            return None

    def decls(self) -> tuple:
        decls = []
        while True:
            name = self.expect_name()
            if not self.peek().is_op("["):
                raise self.error(f"parameter '{name}' needs a shape, e.g. {name}[m, n]")
            decls.append(N.Decl(name, self.shape()))
            if not self.peek().is_op(","):
                return tuple(decls)
            self.advance()

    def where(self) -> tuple:
        if not self.peek().is_kw("where"):
            return ()
        self.advance()
        saved, self.in_where = self.in_where, True
        try:
            defs = [self.where_def()]
            while True:
                if self.peek().is_op(","):
                    self.advance()
                elif not self.starts_definition_line():
                    break
                defs.append(self.where_def())
        finally:
            self.in_where = saved
        return tuple(defs)

    def starts_definition_line(self) -> bool:
        """Is the next token the first on its line and the start of `name ... =`?"""
        t = self.peek()
        if t.kind != "NAME" or self.i == 0 or self.toks[self.i - 1].line >= t.line:
            return False
        save = self.i
        try:
            lhs = self.try_lhs()
            return lhs is not None and self.peek().is_op("=")
        finally:
            self.i = save

    def where_def(self):
        lhs = self.try_lhs()
        if lhs is None or not self.peek().is_op("="):
            raise self.error("expected a definition (name = ...) after 'where'")
        self.advance()
        name, params, index = lhs
        return N.Def(name, params, index, self.expr(0))

    def strategy(self):
        target = self.advance().value
        self.advance()                                   # via
        solver = self.value()
        while self.peek().is_op(">>"):                   # lbfgs(100) >> newton
            self.advance()
            solver = N.BinOp(">>", solver, self.value())
        opts = []
        key = None
        while True:
            if self.peek().kind == "NAME":
                key = self.advance().value
            elif (key is not None and self.peek().is_op(",")
                  and self.peek(1).kind == "NAME" and self.peek(2).is_op(":")):
                self.advance()           # start A: 1.88, b: 0.92 continues 'start'
            else:
                break
            tgt = None
            if self.peek().kind == "NAME" and self.peek(1).is_op(":"):
                tgt = self.advance().value
                self.advance()
            opts.append(N.Option(key, tgt, self.value()))
        return N.Strategy(target, solver, tuple(opts))

    def value(self):
        """Strategy option values: atoms with calls/indexing, or a range."""
        v = self.expr(POSTFIX_BP - 1)
        if self.peek().is_op(".."):
            self.advance()
            v = N.BinOp("..", v, self.expr(POSTFIX_BP - 1))
        return v

    # -------------------------------------------------------------- types

    def type_(self):
        t = self.peek()
        if t.is_op("["):
            base = N.TShape(self.shape())
        elif t.is_op("("):
            self.advance()
            items = [self.type_()]
            while self.peek().is_op(","):
                self.advance()
                items.append(self.type_())
            self.expect_op(")", "to close the tuple type")
            base = N.TTuple(tuple(items))
        elif t.kind == "NAME" and t.value in TYPE_NAMES:
            self.advance()
            shape = self.shape() if (self.peek().is_op("[") and t.glued_next) else None
            base = N.TBase(t.value, shape)
        elif t.kind == "NAME" and t.glued_next and self.peek(1).is_op("["):
            self.advance()
            self.advance()
            args = [self.type_()]
            while self.peek().is_op(","):
                self.advance()
                args.append(self.type_())
            self.expect_op("]", "to close the type arguments")
            base = N.TGeneric(t.value, tuple(args))
        else:
            # a range in the place of a type is the domain of a function unknown: 0..1 -> R
            base = self.expr(0) if t.kind != "EOF" and not t.is_op(")") and not t.is_op("]") else None
            if not N.is_range(base):
                raise self.error("expected a type (R, R[n], [m, n], R -> R, 0..1 -> R), "
                                 f"found {t.describe()}")
        if self.peek().is_op("->"):
            self.advance()
            return N.TFun(base, self.type_())
        return base

    def shape(self) -> tuple:
        self.expect_op("[")
        return self.delimited(lambda: self.expr_list("]"))

    # -------------------------------------------------------------- expressions

    def expr(self, rbp: int):
        left = self.nud()
        while True:
            lbp, action = self.led_info()
            if lbp <= rbp:
                return left
            left = self.led(left, lbp, action)

    def index_list(self) -> tuple:
        """Index entries: expressions, with ':' standing for a whole axis."""
        if self.peek().is_op("]"):
            self.advance()
            return ()
        items = [self.index_entry()]
        while self.peek().is_op(","):
            self.advance()
            items.append(self.index_entry())
        self.expect_op("]")
        return tuple(items)

    def index_entry(self):
        if self.peek().is_op(":"):
            self.advance()
            return N.All()
        return self.expr(0)

    def expr_list(self, close: str) -> tuple:
        """Comma-separated expressions; consumes the closing bracket."""
        if self.peek().is_op(close):
            self.advance()
            return ()
        items = [self.expr(0)]
        while self.peek().is_op(","):
            self.advance()
            items.append(self.expr(0))
        self.expect_op(close)
        return tuple(items)

    def led_info(self):
        t = self.peek()
        if t.kind in ("NEWLINE", "EOF"):
            return 0, None
        if self.in_where and self.starts_definition_line():
            return 0, None
        if t.kind in ("NAME", "NUM", "STR"):
            return JUXT_BP, "juxt"
        if t.kind == "KW":
            if t.value in LOGIC:
                return LOGIC[t.value], "binary"
            if self.binder_kind():
                return JUXT_BP, "juxt"
            return 0, None
        v = t.value
        if v == "-" and t.space_before and t.glued_next:
            return JUXT_BP, "negjuxt"          # f -x: apply f to (-x)
        if v == "'" and not t.space_before:
            return POSTFIX_BP, "deriv"
        if v == "[":
            return POSTFIX_BP, "index"
        if v == "(":
            return (JUXT_BP, "juxt") if t.space_before else (POSTFIX_BP, "call")
        if v == "||":
            return (0, None) if self.norm > 0 else (JUXT_BP, "juxt")
        if self.binder_kind():
            return JUXT_BP, "juxt"
        if v in BINARY:
            return BINARY[v], "binary"
        if v in ("?", "\\"):
            return JUXT_BP, "juxt"
        return 0, None

    def led(self, left, lbp: int, action: str):
        if action == "juxt":
            return N.App(left, self.expr(JUXT_BP))
        t = self.advance()
        if action == "binary":
            op = t.value
            if op in ("^", "**"):
                saved, self.in_exponent = self.in_exponent, True
                try:
                    right = self.expr(lbp - 1)
                finally:
                    self.in_exponent = saved
            else:
                right = self.expr(lbp - 1 if op in RIGHT_ASSOC else lbp)
            if op in NONASSOC:
                nxt = self.peek()
                if nxt.kind == "OP" and nxt.value in NONASSOC and BINARY[nxt.value] == lbp:
                    raise self.error(f"'{op}' and '{nxt.value}' cannot be chained; add parentheses", nxt)
            return N.BinOp(op, left, right)
        if action == "negjuxt":
            return N.App(left, N.Neg(self.expr(JUXT_BP)))
        if action == "deriv":
            return N.Deriv(left)
        if action == "index":
            return N.Index(left, self.delimited(self.index_list))
        if action == "call":
            return N.Call(left, self.delimited(lambda: self.expr_list(")")))
        raise AssertionError(action)

    def nud(self):
        kind = self.binder_kind()
        if kind:
            return self.binder(kind)
        t = self.advance()
        if t.kind == "NUM":
            return N.Num(t.value)
        if t.kind == "STR":
            return N.Str(t.value)
        if t.kind == "NAME":
            if t.value == "E":
                raise self.error("'E' is reserved for expectation: write E[x ~ D] f", t)
            return N.Name(t.value)
        if t.kind == "KW":
            if t.value == "not":
                return N.Not(self.expr(NOT_BP))
            raise self.error(f"unexpected keyword '{t.value}'", t)
        if t.kind == "OP":
            v = t.value
            if v == "?":
                return N.Param(self.expect_name())
            if v == "[":
                return N.Vec(self.delimited(lambda: self.expr_list("]")))
            if v == "(":
                return self.delimited(self.paren)
            if v == "||":
                return self.norm_expr(t)
            if v == "-":
                # in an exponent the minus takes only the next tight factor:
                # 10^-3 x is (10^-3) x; write 10^(-3 x) for the other reading
                return N.Neg(self.expr(JUXT_BP if self.in_exponent else NEG_BP))
            if v == "\\":
                return self.lambda_()
        raise self.error(f"expected an expression, found {t.describe()}", t)

    def paren(self):
        if self.peek().is_op(")"):
            self.advance()
            return N.Tup(())
        first = self.expr(0)
        if not self.peek().is_op(","):
            self.expect_op(")")
            return first
        items = [first]
        while self.peek().is_op(","):
            self.advance()
            items.append(self.expr(0))
        self.expect_op(")")
        return N.Tup(tuple(items))

    def norm_expr(self, open_tok: Token):
        self.norm += 1
        inner = self.expr(0)
        self.norm -= 1
        close = self.peek()
        if not close.is_op("||"):
            raise self.error(f"norm opened here is not closed (found {close.describe()})", open_tok)
        self.advance()
        sub = None
        if close.glued_next and self.peek().is_op("_") and self.peek().glued_next \
                and self.peek(1).kind == "NUM":
            self.advance()
            sub = self.advance().value
        return N.Norm(inner, sub)

    def lambda_(self):
        params = []
        while self.peek().kind == "NAME":
            params.append(self.advance().value)
        if not params:
            raise self.error("a lambda needs at least one parameter: \\x. body")
        self.expect_op(".", "after the lambda's parameters")
        # a lambda body is a fresh context: an enclosing exponent must not
        # change how a prefix minus inside it binds
        saved, self.in_exponent = self.in_exponent, False
        try:
            return N.Lambda(tuple(params), self.expr(0))
        finally:
            self.in_exponent = saved

    def binder(self, kind: str):
        # softmax[a] e is sugar for %[a] -e (weights ~ exp(+e/t)), so the
        # reader of a policy need not flip a sign; one node kind downstream
        negate, kind = kind == "softmax", ("soft" if kind == "softmax" else kind)
        opener = self.advance()
        binds, temp, bare = (), None, True
        if opener.glued_next and self.peek().is_op("["):
            self.advance()
            bare = False
            binds, temp = self.delimited(self.binds)
            self.expect_op("]", "to close the binder")
        body_start = self.i
        # a binder body is a fresh context, like a bracketed group: 2^+[i] -x i
        # must read its body the way +[i] -x i reads alone
        saved_exp, self.in_exponent = self.in_exponent, False
        multiplies = kind in ("sum", "prod", "int")
        if multiplies:
            self._red_body_starts.append(body_start)
        try:
            body = self.expr(body_bp(kind))
        finally:
            self.in_exponent = saved_exp
            if multiplies:
                self._red_body_starts.pop()
        if not self.span_wrapped(body_start, self.i):
            self.check_reduction_body(kind, binds, body, opener)
        if negate:
            body = N.Neg(body)
        cons = ()
        if kind in N.SELECTION_KINDS and self.peek().is_kw("st"):
            self.advance()
            items = [self.expr(0)]
            while self.peek().is_op(","):
                self.advance()
                items.append(self.expr(0))
            cons = tuple(items)
        return N.Binder(kind, binds, body, temp, cons, bare)

    def _ends_in_greedy_additive(self, e) -> bool:
        """True when e is (or ends, through Neg or a product, in) a greedy
        binder whose body swallowed an unparenthesized '+' or '-'."""
        seen = 0
        while seen < 16:
            seen += 1
            if isinstance(e, N.Binder) and id(e.body) in self._greedy_bodies:
                return True
            if isinstance(e, N.Neg):
                e = e.expr
            elif isinstance(e, N.BinOp) and e.op in ("*", "/", "^", "**"):
                # a greedy binder can only be the trailing factor; walk
                # through powers too (a^_[j] ...), review F62
                e = e.left if isinstance(e.right, N.Num) else e.right
            elif isinstance(e, N.App):
                # juxtaposition multiplies like '*': 1.0 _[j] ... (F62)
                e = e.arg
            elif isinstance(e, N.Binder):
                # a derivative or E whose own body ends in the greedy
                # binder: '[x] _[j] ... + c (F62)
                e = e.body
            else:
                return False
        return False

    def span_wrapped(self, start: int, end: int) -> bool:
        """Were the tokens [start, end) one parenthesized group? Parens are not
        kept in the tree, so look at the source tokens."""
        if end <= start or not self.toks[start].is_op("("):
            return False
        depth = 0
        for k in range(start, end):
            t = self.toks[k]
            if t.is_op("(", "["):
                depth += 1
            elif t.is_op(")", "]"):
                depth -= 1
            if depth == 0 and k < end - 1:
                return False
        return True

    def check_reduction_body(self, kind: str, binds: tuple, body, opener: Token):
        """An index reduction's body extends over `+` and `-`; warn when a
        trailing additive term never mentions the index -- the writer probably
        meant (+[i] f(i)) - g, not +[i] (f(i) - g)."""
        if kind not in ("sum", "prod", "int", "min", "max", "soft", "lse",
                        "grad", "E"):
            return
        terms: list = []
        _additive_terms(body, terms)
        greedy = ("min", "max", "soft", "lse", "E")
        if kind in greedy:
            # The shift property makes a greedy additive body harmless on
            # its own, but a sum, product or integral wrapped AROUND it
            # multiplies the swallowed trailing term once per index --
            # the same trap one level down (review F58). Remember which
            # bodies a greedy binder swallowed, so the enclosing
            # reduction can refuse.
            # ... unless the swallowed additive is closed by a ')' the
            # writer put there: then the grouping is explicit, the
            # trailing term is inside on purpose, and the enclosing
            # reduction has nothing to refuse (review F62). The ')'
            # exculpates only when its matching '(' was opened INSIDE
            # the enclosing reduction's body -- a group around the
            # whole outer sum leaves the trap intact (F78).
            if self.peek().is_op(")"):
                k, depth = self.i - 1, 0
                while k >= 0:
                    t = self.toks[k]
                    if t.is_op(")", "]"):
                        depth += 1
                    elif t.is_op("(", "["):
                        if depth == 0:
                            break
                        depth -= 1
                    k -= 1
                if not self._red_body_starts or k >= self._red_body_starts[-1]:
                    return
            if len(terms) >= 2:
                self._greedy_bodies.add(id(body))
            elif terms and self._ends_in_greedy_additive(terms[0]):
                self._greedy_bodies.add(id(body))
            return
        if not binds or not all(isinstance(b, (N.BindVar, N.BindIn)) for b in binds):
            return
        names = frozenset(b.name for b in binds)
        if len(terms) < 2:
            if kind in ("sum", "prod", "int") and terms \
                    and self._ends_in_greedy_additive(terms[0]):
                sym = {"sum": "+", "prod": "*", "int": "int"}[kind]
                idx = ", ".join(sorted(names))
                raise self.error(
                    f"the body of {sym}[{idx}] ends in a reduction that "
                    f"reaches across '+' or '-', so the trailing term is "
                    f"summed once per index: parenthesize the inner body, "
                    f"or write ({sym}[{idx}] ...) + ... to keep the "
                    f"trailing term outside", opener)
            return
        if kind in ("sum", "prod", "int"):
            # The binder decision (letter, 17 Dec 2026): a binder must
            # stop at a top-level '+' or '-' exactly when a trailing
            # term would change its answer. A sum, product or integral
            # multiplies a trailing penalty by the term count or the
            # domain size -- the documented silent-wrong-answer trap --
            # so the ambiguous form is an error, not a guess. E, min,
            # max, softmin and lse keep their greedy bodies: a trailing
            # constant commutes out of them exactly (the shift
            # property) -- UNLESS a sum, product or integral is wrapped
            # around them, which multiplies the swallowed term once per
            # index; that nested case is refused above (review F58).
            # A later release may let sum/prod/int
            # stop at a top-level additive, and today's mandatory
            # parentheses mean the same thing under both rules.
            sym = {"sum": "+", "prod": "*", "int": "int"}[kind]
            idx = ", ".join(sorted(names))
            raise self.error(
                f"the body of {sym}[{idx}] reaches across '+' or '-': write "
                f"{sym}[{idx}] (...) to reduce over the whole sum, or "
                f"({sym}[{idx}] ...) + ... to stop the reduction first",
                opener)
        if kind == "grad":
            # For a derivative the additive span is suspect even when every
            # term mentions the variable: '[z] f(z) + g(z) differentiates the
            # WHOLE sum, while handwritten math reads the prime as binding
            # tightly -- residuals written that way "converge" to constants
            # with zero gradient. Parenthesized bodies never reach here.
            idx = ", ".join(sorted(names))
            warnings.warn(
                f"line {opener.line}, col {opener.col}: the body of '[{idx}] extends "
                f"across '+' and '-', so the whole sum is differentiated; write "
                f"('[{idx}] ...) + ... to differentiate one term, or '[{idx}] (...) "
                f"if the sum is meant",
                SelWarning, stacklevel=99)
            return

    def binds(self):
        if self.peek().is_op("]"):
            return (), None
        binds = [self.bind()]
        temp = None
        while True:
            if self.peek().is_op(","):
                self.advance()
                binds.append(self.bind())
                continue
            if self.peek().is_op(";"):
                self.advance()
                temp = self.expr(0)
            return tuple(binds), temp

    def bind(self):
        if self.peek().is_op("("):
            self.advance()
            names = [self.expect_name()]
            while self.peek().is_op(","):
                self.advance()
                names.append(self.expect_name())
            self.expect_op(")")
            self.expect_op("~", "after a tuple pattern")
            return N.BindDraw(tuple(names), self.expr(0), True)
        name = self.expect_name()
        t = self.peek()
        if t.is_op("~"):
            self.advance()
            return N.BindDraw((name,), self.expr(0), False)
        if t.is_op(":"):
            self.advance()
            nxt = self.peek()
            if nxt.is_op("[") or (nxt.kind == "NAME" and nxt.value in TYPE_NAMES):
                ty = self.type_()
                t2 = self.peek()
                if t2.kind == "OP" and t2.value in RELOPS:     # p: [3] >= 0
                    self.advance()
                    return N.BindRel(name, t2.value, self.expr(0), ty)
                return N.BindType(name, ty)
            if nxt.is_op("("):                 # a tuple function type: u: (R, R) -> R
                save = self.i
                try:
                    ty = self.type_()
                    if isinstance(ty, N.TFun):
                        return N.BindType(name, ty)
                except ParseError:
                    pass
                self.i = save
            dom = self.expr(0)
            if N.is_range(dom) and self.peek().is_op("->"):   # u: 0..1 -> R, a function on 0..1
                self.advance()
                return N.BindType(name, N.TFun(dom, self.type_()))
            return N.BindIn(name, dom)
        if t.kind == "OP" and t.value in RELOPS:
            self.advance()
            return N.BindRel(name, t.value, self.expr(0))
        return N.BindVar(name)


# ------------------------------------------------------------------ entry points

def parse(src: str) -> list:
    """Parse a whole program into a list of statements."""
    return Parser(src).program()


def parse_expr(src: str):
    """Parse a single expression (handy in tests and the REPL)."""
    p = Parser(src)
    e = p.expr(0)
    if p.peek().kind not in ("NEWLINE", "EOF"):
        raise p.error(f"unexpected {p.peek().describe()} after expression")
    return e
