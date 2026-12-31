"""Compile SEL programs to readable, standalone JAX source.

    python -m sel compile prog.sel -o prog.py --data data.npz

The output is one Python file: the runtime prelude (plain JAX helpers), then
`program(**data)`, which builds every definition as a JAX function and
returns them in a namespace. Selections become `<name>_objective`,
`<name>_init` and `<name>_solve`; iterated selections become one
`lax.scan`. Nothing from the SEL interpreter runs at run time.

The interpreter is used once, at compile time, for what the source leaves
implicit: shapes of untyped variables such as ?w, and strategy arguments.
The output is therefore specialised to the example data's shapes, the way
jax.jit specialises to its arguments' shapes.
"""
from __future__ import annotations

import contextlib
import itertools
import keyword
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import nodes as N
from .evaluator import Let, group_defs, lag_of, one_definition, push_where, src, walk
from .lexer import tokenize
from .parser import parse
from .values import SelError


class CompileError(Exception):
    """A construct the compiler does not handle (yet)."""


def crc(tag: str) -> int:
    return zlib.crc32(tag.encode()) % (2 ** 31)


# python expression for each built-in function, and the kind of what it returns
BUILTINS = {
    "relu": ("jax.nn.relu", "tensor"), "tanh": ("jnp.tanh", "tensor"), "exp": ("jnp.exp", "tensor"),
    "log": ("jnp.log", "tensor"), "sqrt": ("jnp.sqrt", "tensor"), "sigmoid": ("jax.nn.sigmoid", "tensor"),
    "softplus": ("jax.nn.softplus", "tensor"), "abs": ("jnp.abs", "tensor"), "sin": ("jnp.sin", "tensor"),
    "cos": ("jnp.cos", "tensor"), "sign": ("jnp.sign", "tensor"),
    "sg": ("jax.lax.stop_gradient", "tensor"), "select": ("jnp.where", "tensor"), "min": ("vmin", "tensor"),
    "max": ("vmax", "tensor"), "clip": ("jnp.clip", "tensor"), "sum": ("jnp.sum", "tensor"),
    "rng": ("rng", "tensor"), "rngstep": ("rngstep", "tensor"),
    "mod": ("jnp.mod", "tensor"), "floor": ("floor_", "tensor"), "reshape": ("reshape_", "tensor"),
    "len": ("length", "tensor"), "logdet": ("logdet", "tensor"), "atan2": ("jnp.arctan2", "tensor"),
    "erf": ("jax.scipy.special.erf", "tensor"), "log1p": ("jnp.log1p", "tensor"),
    "expm1": ("jnp.expm1", "tensor"),
    "prod": ("jnp.prod", "tensor"), "mean": ("jnp.mean", "tensor"), "std": ("jnp.std", "tensor"),
    "var": ("jnp.var", "tensor"), "softmax": ("jax.nn.softmax", "tensor"),
    "logsumexp": ("jax.scipy.special.logsumexp", "tensor"), "H": ("entropy", "tensor"),
    "xent": ("xent", "tensor"), "norm": ("layer_norm", "tensor"), "top": ("top", "tensor"),
    "topk": ("topk", "tensor"), "sort": ("jnp.sort", "tensor"),
    "concat": ("concat", "tensor"),
    "onehot": ("jax.nn.one_hot", "tensor"), "flat": ("jnp.ravel", "tensor"),
    "standard": ("standard", "tensor"), "KL": ("KL", "tensor"), "N": ("N", "normal"),
    "U": ("U", "dist"), "data": ("Data", "data"), "map": ("lift", "fn"),
}
SPECIAL_CALLS = {"par", "zeros", "ones", "logspace", "linspace", "windows", "vocab", "train", "test",
                 "inputs", "targets", "rows", "classes", "column", "draw", "text", "csv", "npz", "images",
                 "corpus"}
PRELUDE_NAMES = {"jax", "jnp", "np", "math", "itertools", "contextlib", "ravel_pytree", "Ctx", "ap",
                 "contract", "pow_", "div_", "sub_", "is_whole_", "norm2", "xent", "layer_norm", "entropy", "topk", "concat",
                 "grid", "reduce_over", "ck", "fn_", "scan_", "Span", "ranged", "judged_", "within", "vmin", "vmax", "floor_", "rng", "rngstep", "_rng_word", "carry_", "next_", "reshape_", "length", "logdet",
                 "lift", "par", "solve_implicit", "solve_kkt", "solve_eq", "rule_solve",
                 "rule_unrolled", "grad_converged",
                 "cheb_fn", "clenshaw", "integrate_box", "gda_scan", "solve_al",
                 "integrate", "deriv", "compose", "fanout", "stack", "use_params", "Module",
                 "modules_in", "init_modules", "CHUNK_ROWS", "CHUNK", "Data", "Windows", "expect_data", "Cat", "probs_of",
                 "second_order", "constrained_second_order", "curvature_verdict", "escape_direction",
                 "SADDLE_DENSE_MAX", "SADDLE_NOTE", "SEARCHED_NOTE", "UNCHECKED_NOTE",
                 "softmin", "expect_cat", "draw", "Normal", "N", "U", "logdensity", "expect_normal",
                 "KL", "newton", "lbfgs", "bfgs", "first_order", "unrolled", "solve", "cached", "app", "top",
                 "standard", "split", "Corpus", "read_corpus", "CORPORA", "read_text", "read_npz", "read_csv", "read_images",
                 "same_range",
                 "program", "CX", "cx", "params", "base_dir", "seed", "samples", "_SCOPE", "_IDS"}
REDUCERS = {"sum": "jnp.sum", "prod": "jnp.prod", "min": "jnp.min", "max": "jnp.max",
            "all": "jnp.all", "any": "jnp.any", "lse": "jax.scipy.special.logsumexp"}


def made(name: str) -> tuple:
    """The functions a selection compiles to, beside its value."""
    return f"{name}_objective", f"{name}_init", f"{name}_solve"


def names_of(source: str) -> set:
    """Every name in a program's text."""
    return {t.value for t in tokenize(source) if t.kind == "NAME"}


@dataclass
class Sym:
    py: str                  # python expression for the value
    kind: str                # tensor fn dist normal data corpus str index rec selection unknown
    rank: int | None = None  # tensor rank when known
    extra: dict = field(default_factory=dict)


class Scope:
    def __init__(self, parent=None, syms=None):
        self.parent, self.syms = parent, dict(syms or {})

    def get(self, name):
        s = self
        while s is not None:
            if name in s.syms:
                return s.syms[name]
            s = s.parent
        return None

    def child(self, syms=None):
        return Scope(self, syms)


class Block:
    """Lines of python at one indentation level, with hoisted statements."""

    def __init__(self, indent: int):
        self.indent, self.lines = indent, []

    def emit(self, line: str):
        self.lines.append("    " * self.indent + line)


class Compiler:
    def __init__(self, source: str, data: dict | None = None, base_dir: str | None = None,
                 seed: int = 0, samples: int = 64, name: str = "program", strict: bool = False,
                 config: dict | str | None = None):
        from .program import Program
        self.source, self.name, self.strict = source, name, strict
        self.data = dict(data or {})
        for k, v in self.data.items():
            if callable(v):
                raise CompileError(f"'{k}' is a Python function passed as data; express it in SEL to compile it")
            if k in PRELUDE_NAMES or keyword.iskeyword(k):
                raise CompileError(f"the data name '{k}' clashes with a name the generated code uses; rename it")
        self.prog = Program(source, self.data, seed=seed, samples=samples, base_dir=base_dir,
                            config=config)
        for key in ("dtype", "certify"):
            if key in self.prog.config:
                raise CompileError(f"the config sets {key}, which compiled programs do not "
                                   "support: they run in float64, or wholly in float32 "
                                   "under SEL_F32=1")
        self.samples = samples
        self.stmts = parse(source)
        self.defs = group_defs([s for s in self.stmts if isinstance(s, N.Def)])
        # the SEL prelude (dx, dy, lap, ...): ordinary definitions, shadowed by
        # the program's own names and by data
        from .program import prelude_stmts
        self.modules = {s.name: s for s in self.stmts if isinstance(s, N.Module)}
        self.library = {name: d for name, d in
                        group_defs([s for s in prelude_stmts() if isinstance(s, N.Def)]).items()
                        if name not in self.data and name not in self.defs and name not in self.modules}
        self.defs.update(self.library)
        self.name_everything()
        self.counter = itertools.count()
        self.quad_opt = None
        self.block: Block | None = None
        self.kinds: dict = {}
        self.needs_cx: set = set()
        self.selections: list = []
        self.iterated: list = []
        self.given = (source, data, base_dir, seed, samples, name, strict, config)
        self.reads: dict = {}           # definition -> the definitions its code reads
        self.defining = None
        self.cyclic: set = set()
        self.asking: list = []

    # ------------------------------------------------------------------ helpers

    # A name of the generated code's own starts with an underscore, which no sel
    # name can: otherwise it would hide a variable of the program's called that.
    def tmp(self, stem: str) -> str:
        return f"_{stem}{next(self.counter)}"

    def name_everything(self):
        """Give each name of the program its python name: itself, unless Python
        or the generated code needs that word. Then it gets underscores until it,
        and the functions a selection of that name compiles to, are names that
        nothing else has; so two names never become one."""
        names = names_of(self.source) | set(self.data) | set(self.modules)
        reserved = {n for n in names if keyword.iskeyword(n) or n in PRELUDE_NAMES}
        used = names | PRELUDE_NAMES
        self.pynames = {n: n for n in names - reserved}
        for name in sorted(reserved):
            py = name + "_"
            while keyword.iskeyword(py) or used & {py, *made(py)}:
                py += "_"
            self.pynames[name] = py
            used |= {py, *made(py)}
        # an instance of module `lin` is lin0, lin1, ... beside the unknowns in
        # `params`; `lin1` may be another module, or an unknown
        self.labels = {}
        for name in sorted(self.modules):
            label = name
            while label in self.labels.values() or (label != name and label in names) \
                    or any(re.fullmatch(re.escape(label) + r"\d+", n) for n in names):
                label += "_"
            self.labels[name] = label

    def py(self, name: str) -> str:
        """The python name of a sel name (see name_everything). One that is not in
        the program's text comes from sel's own prelude, in a scope of its own."""
        return self.pynames.get(name) or (name + "_" if keyword.iskeyword(name) or name in PRELUDE_NAMES else name)

    def is_builtin(self, name: str, sc: Scope) -> bool:
        """Does `name` mean sel's own function here, and nothing of the program's?"""
        return sc.get(name) is None and not self.defined(name) \
            and (name in BUILTINS or name in SPECIAL_CALLS)

    def defined(self, name: str) -> bool:
        return name in self.data or name in self.defs or name in self.modules

    def known(self, name: str, sc: Scope) -> bool:
        """Does `name` mean anything here? An index that does is not summed over."""
        return sc.get(name) is not None or self.defined(name) or name in BUILTINS \
            or name in SPECIAL_CALLS or name in ("pi", "inf")

    def has_parameters(self, name: str, sc: Scope) -> bool:
        """Is `name` a module, or a function made of one? `^[net] ...` chooses its
        parameters; with any other name it is an index (Evaluator.is_continuous)."""
        seen, todo = set(), [] if sc.get(name) is not None else [name]
        while todo:
            n = todo.pop()
            if n in self.modules:
                return True
            if n in self.defs and n not in seen and self.def_kind(n) == "fn":
                seen.add(n)
                d = self.defs[n]
                todo += [m.id for m in walk(push_where(d.body, d.where)) if isinstance(m, N.Name)]
        return False

    @contextlib.contextmanager
    def scope_of(self, name: str):
        """Where the definition `name` reads its names: one of sel's prelude sees
        the prelude and the built-in functions, never the program's `min`."""
        if name not in self.library:
            yield
            return
        outer = self.data, self.defs, self.modules
        self.data, self.defs, self.modules = {}, self.library, {}
        try:
            yield
        finally:
            self.data, self.defs, self.modules = outer

    def emit(self, line: str):
        self.block.emit(line)

    def in_block(self, indent: int):
        outer = self.block
        self.block = Block(indent)
        return outer

    # ------------------------------------------------------------------ static kinds

    def def_kind(self, name: str) -> str:
        if name in self.kinds:
            return self.kinds[name]
        self.kinds[name] = "unknown"           # recursion guard
        d = self.defs[name]
        if isinstance(d, tuple):
            k = "iterated" if self.is_iterated(d) else "tensor"
        elif d.params is not None:
            k = "fn"
        elif d.index is not None:
            k = "tensor"
        elif isinstance(d.body, N.Binder) and d.body.kind in ("argmin", "argmax"):
            k = "selection"
        else:
            with self.scope_of(name):
                k = self.kind(push_where(d.body, d.where), Scope())
            # y = g(0.5) with g(a) = @[z] ... is that answer, a value; only a
            # definition that is itself a selection is solved by name
            k = "tensor" if k == "selection" else k
        self.kinds[name] = k
        return k

    def fn_return_kind(self, name: str) -> str:
        d = self.defs.get(name)
        if name in self.asking:                 # f(x) = f(x): the cycle is refused later
            return "unknown"
        self.asking.append(name)
        try:
            return self._fn_return_kind(name, d)
        finally:
            self.asking.pop()

    def _fn_return_kind(self, name: str, d) -> str:
        if isinstance(d, N.Def) and d.params is not None:
            if d.index is not None:
                return "tensor"
            sc = Scope(None, {p: Sym(p, "unknown") for p in d.params})
            with self.scope_of(name):
                return self.kind(push_where(d.body, d.where), sc)
        if name in self.modules:
            return "fn"
        if name in BUILTINS:
            return BUILTINS[name][1]
        return {"windows": "data", "train": "data", "test": "data", "images": "data",
                "text": "corpus", "corpus": "corpus", "draw": "tensor", "par": "fn"}.get(name, "tensor")

    def kind(self, e, sc: Scope) -> str:
        if isinstance(e, (N.Num, N.Norm, N.Neg, N.Not, N.Deriv, N.Vec)):
            return "fn" if isinstance(e, N.Deriv) else "tensor"
        if isinstance(e, N.Str):
            return "str"
        if isinstance(e, (N.Name, N.Param)):
            name = e.id if isinstance(e, N.Name) else e.name
            s = sc.get(name)
            if s is not None:
                return s.kind
            return self.global_kind(name)
        if isinstance(e, N.Lambda):
            return "fn"
        if isinstance(e, Let):
            inner = sc.child({d.name: Sym(d.name, "unknown") for d in e.defs})
            return self.kind(e.body, inner)
        if isinstance(e, N.BinOp):
            if e.op in (">>", "&"):
                return "fn"
            if e.op in ("^", "**") and self.kind(e.left, sc) == "fn":
                return "fn"
            return "tensor"
        if isinstance(e, N.Binder):
            if e.kind == "soft":
                return "dist"
            if e.kind in ("argmin", "argmax"):
                return "selection"
            return "tensor"
        if isinstance(e, N.Call):
            if isinstance(e.fn, N.Name) and sc.get(e.fn.id) is None:
                if e.fn.id in ("train", "test") and e.args and self.is_builtin(e.fn.id, sc):
                    return self.kind(e.args[0], sc)
                return self.fn_return_kind(e.fn.id)
            return "unknown"
        if isinstance(e, N.App):
            fk = self.kind(e.fn, sc)
            if fk == "fn":
                if isinstance(e.fn, N.Name) and sc.get(e.fn.id) is None:
                    return self.fn_return_kind(e.fn.id)
                return "unknown"
            if fk in ("dist", "normal", "tensor"):
                if fk == "tensor" and self.kind(e.arg, sc) == "fn":
                    return "fn"          # p log: a tensor juxtaposed with a function scales it
                return "tensor"
            return "unknown"
        if isinstance(e, N.Index):
            return "tensor"
        if isinstance(e, N.Tup):
            return "tuple"
        return "unknown"

    def global_kind(self, name: str) -> str:
        if name in self.data:
            v = self.data[name]
            from .data import Corpus
            from .values import DataSet
            if isinstance(v, DataSet):
                return "data"
            if isinstance(v, Corpus):
                return "corpus"
            if isinstance(v, str):
                return "str"
            return "tensor"
        if name in self.defs:
            return self.def_kind(name)
        if name in self.modules:
            return "ctor"
        if name in BUILTINS or name in SPECIAL_CALLS:
            return "fn"
        if name in ("inf", "pi"):
            return "tensor"
        raise CompileError(f"unknown name '{name}'")

    def rank(self, e, sc: Scope):
        if isinstance(e, N.Num):
            return 0
        if isinstance(e, N.Norm):
            return 0
        if isinstance(e, (N.Name, N.Param)):
            name = e.id if isinstance(e, N.Name) else e.name
            s = sc.get(name)
            if s is not None:
                return s.rank
            if name in self.data and not callable(self.data[name]):
                v = self.data[name]
                return int(np.ndim(v)) if isinstance(v, (np.ndarray, int, float, np.generic)) else None
            return None
        if isinstance(e, N.Index):
            r = self.rank(e.base, sc)
            if r is None or any(isinstance(a, N.BinOp) and a.op == ".." for a in e.args):
                return None
            return r - len(e.args) if r - len(e.args) >= 0 else None
        if isinstance(e, N.Neg):
            return self.rank(e.expr, sc)
        if isinstance(e, N.Vec):
            r = self.rank(e.items[0], sc) if e.items else None
            return r + 1 if r is not None else None
        return None

    def is_iterated(self, defs) -> bool:
        return any(isinstance(n, N.Binder) and n.kind in N.SELECTION_KINDS
                   for d in defs for n in walk(push_where(d.body, d.where)))

    # ------------------------------------------------------------------ randomness

    def compute_needs_cx(self):
        """Global functions whose results depend on the random context."""
        random_nodes = lambda body: any(
            (isinstance(n, N.Name) and n.id == "draw") or (isinstance(n, N.Binder) and n.kind == "E")
            for n in walk(body))
        bodies = {}
        for name, d in self.defs.items():
            if isinstance(d, N.Def) and d.params is not None and name not in self.library:
                bodies[name] = push_where(d.body, d.where)
        changed = True
        while changed:
            changed = False
            for name, body in bodies.items():
                if name in self.needs_cx:
                    continue
                calls = {n.id for n in walk(body) if isinstance(n, N.Name)}
                if random_nodes(body) or calls & self.needs_cx:
                    self.needs_cx.add(name)
                    changed = True
        # functions that can reach a draw(...): their calls fold the call site
        # into the draw key, so two calls are independent samples (SEL-17)
        self.reaches_draw: set = set()
        changed = True
        while changed:
            changed = False
            for name, body in bodies.items():
                if name in self.reaches_draw:
                    continue
                names = {n.id for n in walk(body) if isinstance(n, N.Name)}
                if "draw" in names or names & self.reaches_draw:
                    self.reaches_draw.add(name)
                    changed = True
        # site tags in syntax order, matching the interpreter's numbering, so
        # interpreted and compiled programs draw the same streams
        from dataclasses import fields, is_dataclass
        draws, calls = [], []

        def tagwalk(n):
            if isinstance(n, (tuple, list)):
                for x in n:
                    tagwalk(x)
                return
            if not is_dataclass(n):
                return
            if isinstance(n, N.Call):
                calls.append(n)
                if isinstance(n.fn, N.Name) and n.fn.id == "draw":
                    draws.append(n)
            for f in fields(n):
                tagwalk(getattr(n, f.name))

        tagwalk(self.stmts)
        self._site_nodes = draws + calls                 # keep the ids alive
        self._draw_site_tags = {id(n): i for i, n in enumerate(draws)}
        self._call_site_tags = {id(n): i for i, n in enumerate(calls)}
        self._dk = "()"

    def body_draws(self, body) -> bool:
        return any(isinstance(n, N.Name) and (n.id == "draw" or n.id in self.reaches_draw)
                   for n in walk(body))

    # ------------------------------------------------------------------ expressions

    def expr(self, e, sc: Scope) -> str:
        m = getattr(self, "x_" + type(e).__name__, None)
        if m is None:
            raise CompileError(f"cannot compile {src(e)}")
        return m(e, sc)

    def x_Num(self, e, sc):
        return e.text

    def x_Str(self, e, sc):
        return repr(e.value)

    def x_Tup(self, e, sc):
        items = [self.expr(x, sc) for x in e.items]
        return "(" + ", ".join(items) + ("," if len(items) == 1 else "") + ")"

    def x_Vec(self, e, sc):
        if not e.items:
            raise CompileError("an empty vector literal [] has no shape")
        return "jnp.stack([" + ", ".join(self.expr(x, sc) for x in e.items) + "])"

    def x_Name(self, e, sc):
        s = sc.get(e.id)
        if s is not None:
            if s.kind == "rec":
                raise CompileError(f"'{e.id}' can only be read as {e.id}[t-k] inside its own equation")
            return s.py
        return self.global_ref(e.id)

    def x_Param(self, e, sc):
        s = sc.get(e.name)
        if s is None:
            raise CompileError(f"?{e.name} must appear inside a selection")
        return s.py

    def global_ref(self, name: str) -> str:
        if name in self.data:
            return self.py(name)
        if name in self.defs:
            self.reads.setdefault(self.defining, set()).add(name)
            k = self.def_kind(name)
            d = self.defs[name]
            if isinstance(d, N.Def) and d.params is not None:
                return self.py(name)
            if k == "selection":
                return f"{self.py(name)}()"
            return f"{self.py(name)}()"
        if name in self.modules:
            return self.py(name)
        if name in BUILTINS:
            return BUILTINS[name][0]
        if name == "inf":
            return "jnp.inf"
        if name == "pi":
            return "jnp.pi"
        raise CompileError(f"'{name}' cannot be used as a value here")

    def x_Norm(self, e, sc):
        x = self.expr(e.expr, sc)
        if e.sub is None:
            return f"norm2({x})"
        if e.sub == "1":
            return f"jnp.sum(jnp.abs({x}))"
        return f"jnp.sum(jnp.abs({x}) ** {e.sub}) ** (1 / {e.sub})"

    def x_Neg(self, e, sc):
        return f"-({self.expr(e.expr, sc)})" if not isinstance(e.expr, (N.Name, N.Num, N.Index, N.Call)) \
            else f"-{self.expr(e.expr, sc)}"

    def x_Not(self, e, sc):
        return f"jnp.logical_not({self.expr(e.expr, sc)})"

    def x_BinOp(self, e, sc):
        op = e.op
        if op == "^" and isinstance(e.left, N.Norm) and e.left.sub is None and e.right == N.Num("2"):
            inner = self.expr(e.left.expr, sc)
            return f"jnp.sum({self.paren(e.left.expr, inner)} ** 2)"
        if op == ">>":
            parts = []

            def flat(x):
                if isinstance(x, N.BinOp) and x.op == ">>":
                    flat(x.left)
                    flat(x.right)
                else:
                    parts.append(self.expr(x, sc))
            flat(e)
            return f"compose({', '.join(parts)})"
        if op == "&":
            return f"fanout({self.expr(e.left, sc)}, {self.expr(e.right, sc)})"
        if op in ("**", "^") and self.kind(e.left, sc) == "fn":
            if op == "**":
                return f"stack(lambda: {self.expr(e.left, sc)}, {self.expr(e.right, sc)})"
            return f"compose(*[{self.expr(e.left, sc)}] * _int({self.expr(e.right, sc)}))"
        if op == "..":
            raise CompileError(f"a range {src(e)} can only appear in a binder domain or a slice")
        a, b = self.expr(e.left, sc), self.expr(e.right, sc)
        if op == ".":
            return f"contract({a}, {b})"
        if op in ("and", "or"):
            return f"jnp.logical_{op}({a}, {b})"
        if op in ("^", "**"):
            ta, tb = self.whole_tree(e.left, sc), self.whole_tree(e.right, sc)
            if "None" in (ta, tb) or (ta == a and tb == b and a.isdigit() and b.isdigit()):
                return f"pow_({a}, {b})"
            return f"pow_({a}, {b}, {ta}, {tb})"
        if op == "/":
            return f"div_({a}, {b})" if self._plain_number(e.left) and self._plain_number(e.right) \
                else f"{self.paren(e.left, a)} / {self.paren(e.right, b)}"
        pyop = {"=": "==", "!=": "!="}.get(op, op)
        a = self.paren(e.left, a)
        b = self.paren(e.right, b)
        return f"{a} {pyop} {b}"

    @staticmethod
    def _plain_number(node):
        return isinstance(node, N.Num)

    @staticmethod
    def paren(node, code):
        simple = isinstance(node, (N.Name, N.Num, N.Index, N.Call, N.Norm, N.Param, N.Tup))
        return code if simple else f"({code})"

    def chooses_a_function(self, e) -> bool:
        """Is e the name of a selection whose one unknown is a function?"""
        d = self.defs.get(e.id) if isinstance(e, N.Name) else None
        body = push_where(d.body, d.where) if isinstance(d, N.Def) else None
        return isinstance(body, N.Binder) and len(body.binds) == 1 \
            and isinstance(body.binds[0], N.BindType) and isinstance(body.binds[0].type, N.TFun)

    def x_App(self, e, sc):
        # log D x: the log-density of distribution D at x
        if isinstance(e.fn, N.App) and isinstance(e.fn.fn, N.Name) and e.fn.fn.id == "log" \
                and self.is_builtin("log", sc) and self.kind(e.fn.arg, sc) in ("dist", "normal"):
            return f"logdensity({self.expr(e.fn.arg, sc)}, {self.expr(e.arg, sc)})"
        # map f: higher-order -- lifts f, never composes with it
        if isinstance(e.fn, N.Name) and e.fn.id == "map" and self.is_builtin("map", sc) \
                and self.kind(e.arg, sc) == "fn":
            return f"lift({self.expr(e.arg, sc)})"
        fk, xk = self.kind(e.fn, sc), self.kind(e.arg, sc)
        # a solved selection is its value: a tensor, or the function it chose
        fk = ("unknown" if self.chooses_a_function(e.fn) else "tensor") if fk == "selection" else fk
        xk = ("unknown" if self.chooses_a_function(e.arg) else "tensor") if xk == "selection" else xk
        f, x = self.expr(e.fn, sc), self.expr(e.arg, sc)
        if fk in ("dist", "normal"):
            return f"jnp.exp(logdensity({f}, {x}))"
        if fk in ("fn", "ctor") or (isinstance(e.fn, N.Name) and self.is_builtin(e.fn.id, sc)):
            if xk == "fn":
                return f"compose({x}, {f})"
            if xk == "tuple":
                return f"{f}(*{x})"
            return f"{f}({x})"
        if fk == "tensor" and xk == "tensor":
            ra, rb = self.rank(e.fn, sc), self.rank(e.arg, sc)
            if ra == 0 or rb == 0:
                return f"{self.paren(e.fn, f)} * {self.paren(e.arg, x)}"
            if ra in (1, 2) and rb in (1, 2):
                return f"{self.paren(e.fn, f)} @ {self.paren(e.arg, x)}"
            return f"ap({f}, {x})"
        return f"app({f}, {x})"

    def x_Call(self, e, sc):
        args = [self.expr(a, sc) for a in e.args]
        if isinstance(e.fn, N.Name) and sc.get(e.fn.id) is None:
            name = e.fn.id
            builtin = self.is_builtin(name, sc)
            special = self.special_call(name, e, args, sc) if builtin else None
            if special is not None:
                return special
            if builtin and name == "log" and len(e.args) == 1 and self.kind(e.args[0], sc) in ("dist", "normal"):
                return f"(lambda _v: logdensity({args[0]}, _v))"
            if name in self.data or name in self.defs:
                self.refuse_a_number(name)
            if name in self.defs and name in self.needs_cx:
                self.reads.setdefault(self.defining, set()).add(name)
                extra = ["cx=cx"]
                if name in self.reaches_draw:
                    tag = self._call_site_tags.get(id(e), 0)
                    extra.append(f"_dk={self._dk} + ({tag},)")
                return f"{self.py(name)}({', '.join(args + extra)})"
        fk = self.kind(e.fn, sc)
        f = self.expr(e.fn, sc)
        if fk in ("dist", "normal") and len(args) == 1:
            return f"jnp.exp(logdensity({f}, {args[0]}))"
        if fk == "tensor":                      # by its looks: say so if it is one after all
            return f"fn_({f}, {src(e.fn)!r})({', '.join(args)})"
        return f"{f}({', '.join(args)})"

    def refuse_a_number(self, name):
        """x(2) where x is certainly a number or a tensor."""
        def number(e):
            if isinstance(e, N.BinOp) and e.op in ("+", "-", "*", "/", "^", "**"):
                return number(e.left) and number(e.right)
            if isinstance(e, N.App):
                return number(e.fn) and number(e.arg)
            return self.rank(e, Scope()) is not None

        d = self.defs.get(name)
        if name in self.data:
            certain = number(N.Name(name))
        else:
            certain = isinstance(d, tuple) or (d.params is None and (d.index is not None or number(d.body)))
        if certain:
            raise CompileError(f"{name} is not a function")

    def special_call(self, name, e, args, sc):
        if name == "par":
            if len(args) != 2:
                raise CompileError("par(n, f) takes a count and a function")
            return f"par(lambda: {args[1]}, {args[0]})"
        if name in ("zeros", "ones"):
            return f"jnp.{name}(({', '.join(args)},))"
        if name in ("logspace", "linspace"):
            return f"_{name}({args[0]}, {args[1]}, {args[2]})"
        if name == "windows":
            ids = args[0] + ".ids" if self.kind(e.args[0], sc) == "corpus" else args[0]
            return f"Windows({ids}, {args[1]})"
        if name == "vocab":
            return f"_len({args[0]}.vocab)"
        if name in ("train", "test"):
            return f"split({args[0]}, {args[1]}, {name!r})"
        if name in ("inputs", "targets"):
            return f"{args[0]}.arrays[{0 if name == 'inputs' else -1}]"
        if name == "rows":
            return f"{args[0]}.n"
        if name == "classes":
            return f"(_int(jnp.max({args[0]}.arrays[-1])) + 1)"
        if name == "column":
            return f"_table_column({args[0]}, {args[1]})"
        if name == "draw":
            # number the call sites in emission (syntax) order, matching the
            # interpreter's draw_site_tag, so each draw is independent (SEL-5)
            site = self._draw_site_tags.get(id(e), 0)
            return f"draw({args[0]}, {args[1]}, cx, {site}, {self._dk})"
        if name == "corpus":
            return f"read_corpus({', '.join(args)})"
        loaders = {"text": "read_text", "csv": "read_csv", "npz": "read_npz", "images": "read_images"}
        if name in loaders:
            path = f"_os.path.join(base_dir, {args[0]})"
            return f"{loaders[name]}({', '.join([path] + args[1:])})"
        return None

    def x_Index(self, e, sc):
        if isinstance(e.base, N.Name):
            s = sc.get(e.base.id)
            if s is not None and s.kind == "rec":
                t, K, carry = s.extra["t"], s.extra["K"], s.py
                k = lag_of(e.args[0], t) if len(e.args) == 1 else None
                if k is None or k > K:
                    raise CompileError(f"inside its own equation, {e.base.id} is read as {e.base.id}[{t}-k]")
                return f"{carry}[{K - k}]"
        base = self.expr(e.base, sc)
        # a constant index into data of known shape: refuse out-of-range at
        # compile time, where the interpreter raises -- the emitted JAX index
        # would silently clamp (SEL-12)
        if isinstance(e.base, N.Name) and e.base.id in self.data \
                and not isinstance(self.data[e.base.id], (str,)) \
                and hasattr(self.data[e.base.id], "shape"):
            shp = self.data[e.base.id].shape
            for axis, a in enumerate(e.args[:len(shp)]):
                vi = None
                if isinstance(a, N.Num) and a.text.isdigit():
                    vi = int(a.text)
                elif isinstance(a, N.Neg) and isinstance(a.expr, N.Num) and a.expr.text.isdigit():
                    vi = -int(a.expr.text)
                if vi is not None and (vi >= shp[axis] or vi < -shp[axis]):
                    raise CompileError(f"{src(e)}: index {vi} is out of bounds for axis "
                                       f"{axis}, which has {shp[axis]} entries")
        parts, items, trees = [], [], []
        for a in e.args:
            if isinstance(a, N.All):
                parts.append(":")
                items.append("_slice(None)")
            elif isinstance(a, N.BinOp) and a.op == "..":
                lo, hi = self.expr(a.left, sc), self.expr(a.right, sc)
                parts.append(f"{lo}:{hi} + 1")
                items.append(f"Span({lo}, {hi})")
            else:
                py = self.expr(a, sc)
                if not (isinstance(a, N.Num) and a.text.isdigit()):
                    py = f"sub_({py}, {self.whole_by_floor(a, sc)}, {src(a)!r}, {src(e)!r})"
                parts.append(py)
                items.append(parts[-1])
            tree = "None" if isinstance(a, N.All) or ".." in getattr(a, "op", "") \
                else self.whole_tree(a, sc)
            trees.append(tree)
        if self.kind(e.base, sc) in ("corpus", "data", "windows"):
            return f"{self.paren(e.base, base)}[{', '.join(parts)}]"
        # checked at trace time, where shapes are static and a concrete index
        # can be refused exactly as the interpreter refuses it (SEL-22)
        known = "" if all(t == "None" or t.isdigit() for t in trees) else f", ({', '.join(trees)},)"
        return f"ck({self.paren(e.base, base)}, ({', '.join(items)},), {src(e)!r}{known})"

    def x_Deriv(self, e, sc):
        return f"deriv({self.expr(e.expr, sc)})"

    def x_Lambda(self, e, sc):
        inner = sc.child({p: Sym(self.py(p), "unknown") for p in e.params})
        return self.function(tuple(self.py(p) for p in e.params), e.body, inner, "fn")

    def x_Let(self, e, sc):
        from .evaluator import recurrence_sccs
        inner = sc.child()
        groups = group_defs(e.defs)
        coupled = {n: scc for scc in recurrence_sccs(groups) for n in scc}
        begun = set()

        def emit(name):
            """The definition of `name`, after those it reads: a where block may
            list them in any order, and the emitted statements run top to bottom."""
            if name in begun:
                return
            names = coupled.get(name, (name,))
            begun.update(names)
            defs = [d for n in names for d in (groups[n] if isinstance(groups[n], tuple) else (groups[n],))]
            for n in [n for d in defs for n in walk(push_where(d.body, d.where))]:
                if isinstance(n, N.Name) and n.id in groups:
                    emit(n.id)
            if name in coupled:
                self.coupled_recurrence(names, groups, inner)
            else:
                self.local_def(name, groups[name], inner)

        for name in groups:
            emit(name)
        return self.expr(e.body, inner)

    # a function: a lambda when the body is one expression, otherwise a hoisted def
    def function(self, params: tuple, body, sc: Scope, stem: str) -> str:
        outer = self.in_block(self.block.indent + 1)
        code = self.expr(body, sc)
        inner = self.block
        self.block = outer
        if not inner.lines:
            return f"(lambda {', '.join(params)}: {code})"
        name = self.tmp(stem)
        self.emit(f"def {name}({', '.join(params)}):")
        for line in inner.lines:
            self.block.lines.append(line)
        self.emit(f"    return {code}")
        return name

    # ------------------------------------------------------------------ ranges

    def ranges(self, names: tuple, body, sc: Scope, exclude=None, fixed=None):
        """[(lo, hi_code)] per index: how far each index can run given what it indexes.

        `exclude` names (one or a collection) whose own lengths must not decide
        the range (a recurrence reading itself); `fixed` maps explicitly ranged
        indices (i: a..b) to (lo_code, hi_code)."""
        excluded = {exclude} if isinstance(exclude, str) else set(exclude or ())
        bound_inside = set()
        for n in walk(body):
            if isinstance(n, N.Binder):
                bound_inside |= {getattr(b, "name", None) for b in n.binds}
                for b in n.binds:
                    if isinstance(b, N.BindDraw):
                        bound_inside |= set(b.names)
            elif isinstance(n, N.Lambda):
                bound_inside |= set(n.params)
            elif isinstance(n, Let):
                bound_inside |= {d.name for d in n.defs}
        out = []
        for var in names:
            lo, his, reads = 0, [], []
            for n in walk(body):
                if not isinstance(n, N.Index) or not isinstance(n.base, N.Name):
                    continue
                if n.base.id in excluded or n.base.id in bound_inside or n.base.id in names:
                    continue
                for axis, a in enumerate(n.args):
                    off = None
                    if a == N.Name(var):
                        off = 0
                    elif isinstance(a, N.BinOp) and a.op in ("+", "-") and a.left == N.Name(var) \
                            and isinstance(a.right, N.Num) and a.right.text.isdigit():
                        off = int(a.right.text) * (1 if a.op == "+" else -1)
                    if off is None:
                        continue
                    base = self.expr(n.base, sc)
                    reads.append(f"({base}.shape[{axis}], {off})")
                    lo = max(lo, -off)
                    his.append((off, f"{base}.shape[{axis}]" + (f" - {off}" if off > 0 else
                                                                f" + {-off}" if off < 0 else "")))
            if fixed and var in fixed:
                # its own range, checked against what it indexes, as the
                # interpreter's Probe does: v[i+1] over i: 0..len(v)-1 overruns
                flo, fhi = fixed[var]
                if reads:
                    both = self.tmp("range")
                    self.emit(f"{both} = ranged({var!r}, {flo}, {fhi}, "
                              f"[{', '.join(dict.fromkeys(reads))}], {src(body)!r})")
                    flo, fhi = 0 if flo == 0 else f"{both}[0]", f"{both}[1]"
                out.append((flo, fhi))
                continue
            if not his:
                raise CompileError(f"cannot tell the range of index '{var}' in {src(body)}")
            # the interpreter's rule (Probe.check): unequal plain lengths are
            # a mistake, unless a shifted mention (s[t+1]) shows the ranges
            # are meant to overlap -- then everything combines by min. Without
            # the check, min() silently truncates the longer tensor (SEL-12)
            plain = list(dict.fromkeys(h for o, h in his if o == 0))
            offs = list(dict.fromkeys(h for o, h in his if o != 0))
            if len(plain) > 1 and not offs:
                plain = [f"same_range({var!r}, {src(body)!r}, {', '.join(plain)})"]
            uniq = plain + offs
            out.append((lo, uniq[0] if len(uniq) == 1 else f"_min({', '.join(uniq)})"))
        return out

    def whole_by_floor(self, e, sc) -> str:
        """Python source that says, when the program runs, whether the
        subscript e is whole by construction: floor(...), or sums, differences
        and products of that and whole numbers (the interpreter's rule)."""
        if isinstance(e, N.Call) and e.fn == N.Name("floor"):
            return "True"
        if isinstance(e, N.Neg):
            return self.whole_by_floor(e.expr, sc)
        if isinstance(e, N.BinOp) and e.op in ("+", "-", "*"):
            return f"({self.whole_by_floor(e.left, sc)} and {self.whole_by_floor(e.right, sc)})"
        if isinstance(e, N.App):                        # 2 floor(x): a product
            return f"({self.whole_by_floor(e.fn, sc)} and {self.whole_by_floor(e.arg, sc)})"
        return f"is_whole_({self.expr(e, sc)})"

    def whole_tree(self, e, sc) -> str:
        """e as the prelude's `whole_bounds` reads it, as python source: indices
        and whole constants joined by + - * ^; "None" for anything else."""
        if isinstance(e, N.Num):
            return e.text if e.text.isdigit() else "None"
        if isinstance(e, N.Neg):
            x = self.whole_tree(e.expr, sc)
            return "None" if x == "None" else f'("neg", {x})'
        if isinstance(e, N.BinOp) and e.op in ("+", "-", "*", "^"):
            x, y = self.whole_tree(e.left, sc), self.whole_tree(e.right, sc)
            return "None" if "None" in (x, y) else f'("{e.op}", {x}, {y})'
        if isinstance(e, N.Name):
            sym = sc.get(e.id)
            if sym is not None and sym.kind not in ("index", "tensor"):
                return "None"
            if sym is None and not (e.id in self.defs and self.def_kind(e.id) == "tensor"
                                    and getattr(self.defs[e.id], "params", None) is None):
                return "None"
            py = self.expr(e, sc)
            name = py[:-2] if py.endswith("()") else py      # a definition is called
            return py if name.isidentifier() else "None"
        return "None"

    @staticmethod
    def range_list(rs) -> str:
        return "[" + ", ".join(f"({lo}, {hi})" for lo, hi in rs) + "]"

    # ------------------------------------------------------------------ binders

    def x_Binder(self, e, sc):
        k = e.kind
        if k in ("argmin", "argmax"):
            return self.inner_selection(e, sc)
        if k in ("min", "max") and any(isinstance(b, (N.BindType, N.BindRel)) or
                                       (isinstance(b, N.BindVar) and self.has_parameters(b.name, sc))
                                       for b in e.binds):
            if isinstance(e.body, N.Binder) and e.body.kind in ("min", "max") and e.body.kind != k:
                raise CompileError("min-max games are not compiled yet")
            return self.inner_selection(e, sc)
        if k == "E":
            return self.expectation(list(e.binds), e.body, e, sc)
        if k == "int":
            if not e.binds or not all(isinstance(b, N.BindIn) and isinstance(b.domain, N.BinOp)
                                      and b.domain.op == ".." for b in e.binds):
                raise CompileError("write integrals as int[t: a..b] f or int[x: a..b, y: c..d] f")
            nq = f", n={int(self.quad_opt)}" if getattr(self, "quad_opt", None) is not None else ""
            if len(e.binds) == 1:
                b = e.binds[0]
                f = self.function((self.py(b.name),), e.body,
                                  sc.child({b.name: Sym(self.py(b.name), "tensor", 0)}), "f")
                return (f"integrate({f}, {self.expr(b.domain.left, sc)}, "
                        f"{self.expr(b.domain.right, sc)}{nq})")
            syms = {b.name: Sym(self.py(b.name), "tensor", 0) for b in e.binds}
            f = self.function(tuple(self.py(b.name) for b in e.binds), e.body, sc.child(syms), "f")
            doms = ", ".join(f"({self.expr(b.domain.left, sc)}, {self.expr(b.domain.right, sc)})"
                             for b in e.binds)
            return f"integrate_box({f}, [{doms}]{nq})"
        if k == "grad":
            (b,) = e.binds
            w = self.expr(N.Name(b.name), sc)
            f = self.function((self.py(b.name),), e.body, sc.child({b.name: Sym(self.py(b.name), "tensor")}), "f")
            return f"jax.grad({f})(jnp.asarray({w}, dtype=jnp.float64))"
        names, fixed = [], {}
        for b in e.binds:
            if isinstance(b, N.BindVar):
                names.append(b.name)
            elif isinstance(b, N.BindIn) and isinstance(b.domain, N.BinOp) and b.domain.op == "..":
                names.append(b.name)         # a..b is inclusive, like A[a..b]
                fixed[b.name] = (self.expr(b.domain.left, sc),
                                 f"{self.expr(b.domain.right, sc)} + 1")
            else:
                raise CompileError(f"index binders take plain names or ranges i: a..b: {src(e)}")
        names = tuple(names)
        rs = self.ranges(names, e.body, sc, fixed=fixed)
        inner = sc.child({n: Sym(self.py(n), "index", 0) for n in names})
        f = self.function(tuple(self.py(n) for n in names), e.body, inner, "f")
        if k == "soft":
            if len(names) != 1:
                raise CompileError("soft selection over one index")
            temp = self.expr(e.temp, sc) if e.temp is not None else "1.0"
            body = e.body
            if isinstance(body, N.Neg):            # %[a] -f(a) is softmax(f)
                g = self.function((self.py(names[0]),), body.expr, inner, "f")
                lo, hi = rs[0]
                if lo == 0:
                    return f"jax.nn.softmax(jax.vmap({g})(jnp.arange({hi})) / {temp})"
            return f"softmin({f}, {rs[0][0]}, {rs[0][1]}, {temp})"
        return f"reduce_over({REDUCERS[k]}, {f}, {self.range_list(rs)})"

    def inner_selection(self, e, sc):
        """A smooth selection inside an expression, compiled to a Newton solve
        that is differentiable by the implicit function theorem (solve_implicit
        / solve_kkt in the prelude). One typed variable; equality constraints
        only; inequality constraints and function unknowns stay interpreted."""
        from .evaluator import Let
        k = e.kind
        if e.bare:
            raise CompileError("a bare @ inside an expression is not compiled yet; name the "
                               "variable and its shape: @[z: [n]] ...")
        if any(isinstance(b, N.BindRel) for b in e.binds):
            raise CompileError("bounds on a nested selection's variables are not compiled yet")
        if len(e.binds) != 1 or not isinstance(e.binds[0], N.BindType) \
                or isinstance(e.binds[0].type, N.TFun):
            raise CompileError("a nested selection compiles with one typed tensor variable, "
                               "e.g. @[z: [3]] ... (function unknowns and multiple variables "
                               "are not compiled yet)")
        b = e.binds[0]
        t = b.type
        start = self.nested_start(e, b.name)
        if isinstance(t, N.TShape):
            dims = [self.expr(s, sc) for s in t.shape]
        elif isinstance(t, N.TBase) and t.name == "R":
            dims = [] if t.shape is None else [self.expr(s, sc) for s in t.shape]
        else:
            raise CompileError(f"cannot compile a selection over values of type {src(t)}")
        shape = "(" + ", ".join(dims) + ("," if len(dims) == 1 else "") + ")"
        x0 = f"jnp.zeros({shape})"
        if start is not None:
            x0 = (f"jnp.broadcast_to(jnp.asarray({self.expr(start, Scope())}, "
                  f"dtype=jnp.float64), {shape})")
        sign = 1.0 if k in ("argmin", "min") else -1.0
        var = self.py(b.name)
        inner_sc = sc.child({b.name: Sym(var, "tensor", len(dims))})

        obj = self.tmp("inner")
        self.emit(f"def {obj}(_z):")
        outer = self.in_block(self.block.indent + 1)
        self.emit(f"{var} = _z.reshape({shape})")
        code = self.expr(e.body, inner_sc)
        self.emit(f"return {sign} * ({code})")
        fb = self.block
        self.block = outer
        self.block.lines.extend(fb.lines)

        if e.constraints:
            ceq = self.tmp("ceq")
            self.emit(f"def {ceq}(_z):")
            outer = self.in_block(self.block.indent + 1)
            self.emit(f"{var} = _z.reshape({shape})")
            parts = []
            for c in e.constraints:
                sc2 = inner_sc.child()
                while isinstance(c, Let):
                    for nm, d in group_defs(c.defs).items():
                        self.local_def(nm, d, sc2)
                    c = c.body
                if not (isinstance(c, N.BinOp) and c.op == "="):
                    raise CompileError("a nested selection with inequality constraints cannot "
                                       "be differentiated; only equality constraints compile")
                parts.append(f"jnp.ravel(jnp.asarray({self.expr(c.left, sc2)} - "
                             f"({self.expr(c.right, sc2)}), dtype=jnp.float64))")
            self.emit(f"return jnp.concatenate([{', '.join(parts)}])")
            fb = self.block
            self.block = outer
            self.block.lines.extend(fb.lines)
            call = f"solve_kkt({obj}, {ceq}, {x0})"
        else:
            call = f"solve_implicit({obj}, {x0})"

        sol = self.tmp("sol")
        self.emit(f"{sol} = {call}.reshape({shape})")
        if k in ("argmin", "argmax"):
            return sol
        return f"({sign} * {obj}(jnp.ravel({sol})))"

    def nested_start(self, e, var: str):
        """The start expression on a nested selection's own via line, or None.
        The line's other options are checked as they are when the program runs."""
        from .solvers import check_disc, strategy_plan
        name, node = getattr(self, "_defines", None) or (None, None)
        if node is not e:
            return None             # not a definition's whole body: it has no via line
        plan = strategy_plan(self.prog.ev, name, None)
        check_disc([], plan, name)
        if plan.method in ("root", "eigen"):
            # solved here as a minimum, an equation can stop where it does not hold
            raise CompileError(f"'{name}': via {plan.method} is not compiled yet; run it with sel, "
                               "or compile with via newton")
        for key in plan.start_ast:
            if key not in ("", var):
                raise CompileError(f"'{name}' has no variable '{key}' to start from; "
                                   f"its variables are: {var}")
        return next(iter(plan.start_ast.values()), None)

    def expectation(self, binds: list, body, node, sc: Scope) -> str:
        if not binds:
            return self.expr(body, sc)
        b, rest = binds[0], binds[1:]
        if not isinstance(b, N.BindDraw):
            raise CompileError(f"E[...] takes draws x ~ D: {src(node)}")
        dk = self.kind(b.dist, sc)
        dist = self.expr(b.dist, sc)
        if dk == "fn" and b.dist == N.Name("N") and self.is_builtin("N", sc):
            dk, dist = "normal", "N()"
        if dk == "data":
            params = ("cx",) + (tuple(self.py(n) for n in b.names) if b.tupled else
                                (f"*_{self.py(b.names[0])}_cols",))
            syms = {n: Sym(self.py(n), "tensor") for n in b.names}
            inner = sc.child(syms)
            if not b.tupled:
                # a single name: the row itself if one column, else the tuple of columns
                outer = self.in_block(self.block.indent + 1)
                v = self.py(b.names[0])
                self.emit(f"{v} = _{v}_cols[0] if _len(_{v}_cols) == 1 else _{v}_cols")
                code = self.expectation(rest, body, node, inner)
                fb = self.block
                self.block = outer
                name = self.tmp("row")
                self.emit(f"def {name}({', '.join(params)}):")
                self.block.lines.extend(fb.lines)
                self.emit(f"    return {code}")
                f = name
            else:
                f = self.function(params, _Rest(rest, body, node), inner, "row")
            return f"expect_data({dist}, {f}, cx, {crc('batch|' + src(node.body))})"
        if dk in ("dist", "unknown"):
            if b.tupled:
                raise CompileError("a discrete distribution draws a single value")
            inner = sc.child({b.names[0]: Sym(self.py(b.names[0]), "index", 0)})
            f = self.function((self.py(b.names[0]),), _Rest(rest, body, node), inner, "f")
            return f"expect_cat({dist}, {f})"
        if dk == "normal":
            shape = self.noise_shape(b, node)
            inner = sc.child({b.names[0]: Sym(self.py(b.names[0]), "tensor")})
            f = self.function(("cx", self.py(b.names[0])), _Rest(rest, body, node), inner, "f")
            tag = crc(f"{b.names[0]}|{src(node.body)}")
            shp = "None" if shape is None else repr(tuple(shape))
            return f"expect_normal({dist}, {shp}, {f}, cx, {tag}, samples)"
        raise CompileError(f"cannot draw from {src(b.dist)} ({dk})")

    def x__Rest(self, e, sc):
        return self.expectation(list(e.binds), e.body, e.node, sc)

    def noise_shape(self, b, node):
        key = (src(node.body), b.names[0], src(b.dist))
        slot = self.prog.ev.noise_slots.get(key)
        if slot is not None and slot.shape is not None:
            return slot.shape
        if isinstance(b.dist, N.Name):
            raise CompileError(f"the shape of '{b.names[0]}' drawn from N is unknown at compile time; "
                               "write N(zeros(n), 1)")
        return None

    # ------------------------------------------------------------------ definitions

    def local_def(self, name, d, sc: Scope):
        """Emit a where-definition as statements; bind it in sc."""
        py = self.py(name)
        if isinstance(d, tuple):
            sc.syms[name] = Sym(py, "tensor")
            self.recurrence(name, d, sc, py)
            return
        body = push_where(d.body, d.where)
        if d.params is not None:
            sc.syms[name] = Sym(py, "fn")
            inner = sc.child({p: Sym(self.py(p), "unknown") for p in d.params})
            self.emit_def(py, tuple(self.py(p) for p in d.params), body, inner, index=d.index)
            return
        if d.index is not None:
            sc.syms[name] = Sym(py, "tensor")
            self.emit(f"{py} = {self.pointwise(d, body, sc)}")
            return
        sc.syms[name] = Sym(py, self.kind(body, sc))
        self.emit(f"{py} = {self.expr(body, sc)}")

    def emit_def(self, py, params: tuple, body, sc: Scope, index=None, extra_params=()):
        self.emit(f"def {py}({', '.join(params + tuple(extra_params))}):")
        outer = self.in_block(self.block.indent + 1)
        if index is not None:
            code = self.pointwise_body(index, body, sc)
        else:
            code = self.expr(body, sc)
        fb = self.block
        self.block = outer
        self.block.lines.extend(fb.lines)
        self.emit(f"    return {code}")

    def pointwise(self, d, body, sc):
        return self.pointwise_body(d.index, body, sc)

    def bindin_range(self, b: N.BindIn, sc) -> tuple:
        """(0, hi_code) for an explicit index range i: 0..n (a..b is inclusive)."""
        dom = b.domain
        if not (isinstance(dom, N.BinOp) and dom.op == ".."):
            raise CompileError(f"'{b.name}' needs a range a..b, e.g. {b.name}: 0..9")
        if dom.left != N.Num("0"):
            raise CompileError(f"the explicit range of a definition's index starts at 0: {b.name}: 0..n")
        return 0, f"{self.expr(dom.right, sc)} + 1"

    def pointwise_body(self, index, body, sc):
        if not all(isinstance(i, (N.Name, N.BindIn)) for i in index):
            raise CompileError("base cases belong to recurrences")
        names = tuple(i.name if isinstance(i, N.BindIn) else i.id for i in index)
        fixed = {i.name: self.bindin_range(i, sc) for i in index if isinstance(i, N.BindIn)}
        body = self.einstein(body, set(names), sc)
        rs = self.ranges(names, body, sc, fixed=fixed or None)
        if any(lo != 0 for lo, _ in rs):
            raise CompileError("a pointwise definition must start at index 0")
        inner = sc.child({n: Sym(self.py(n), "index", 0) for n in names})
        dk0 = self._dk
        if self.body_draws(body):
            # a draw in an indexed definition: fold the index values into the
            # key, so each row gets its own samples (SEL-17)
            self._dk = f"{dk0} + ({', '.join(self.py(n) for n in names)},)"
        f = self.function(tuple(self.py(n) for n in names), body, inner, "at")
        self._dk = dk0
        return f"grid({f}, {self.range_list(rs)})"

    def einstein(self, body, bound: set, sc: Scope):
        terms = []

        def split(e, sign):
            if isinstance(e, N.BinOp) and e.op in ("+", "-"):
                split(e.left, sign)
                split(e.right, sign if e.op == "+" else -sign)
            else:
                terms.append((sign, e))

        split(body, 1)
        changed, out = False, None
        for sign, t in terms:
            names, inner = set(), set()
            for n in walk(t):
                if isinstance(n, N.Index):
                    names |= {a.id for a in n.args if isinstance(a, N.Name)}
                elif isinstance(n, N.Binder):           # indices bound inside the term are not summed
                    for b in n.binds:
                        inner |= set(getattr(b, "names", ())) | {getattr(b, "name", None)}
                elif isinstance(n, N.Lambda):
                    inner |= set(n.params)
            free = sorted(n for n in names if n not in bound and n not in inner and not self.known(n, sc))
            if free:
                changed = True
                t = N.Binder("sum", tuple(N.BindVar(n) for n in free), t)
            out = (t if sign > 0 else N.Neg(t)) if out is None else N.BinOp("+" if sign > 0 else "-", out, t)
        return out if changed else body

    def coupled_recurrence(self, names: tuple, groups: dict, sc: Scope):
        """th[t] = f(om[t-1]), om[t] = g(th[t-1]): one joint lax.scan, mirroring
        Evaluator.mutual_recurrence."""
        info = {}
        for nm in names:
            defs = groups[nm]
            defs = defs if isinstance(defs, tuple) else (defs,)
            one_definition(nm, defs, CompileError)
            general = [d for d in defs if d.index and all(isinstance(i, (N.Name, N.BindIn)) for i in d.index)]
            bases = sorted((d for d in defs if d not in general),
                           key=lambda d: int(d.index[0].text) if isinstance(d.index[0], N.Num) else 0)
            if len(general) != 1 or len(general[0].index) != 1 or any(d.params is not None for d in defs):
                raise CompileError(f"'{nm}': a recurrence is one equation {nm}[t] = ... "
                                   f"plus base cases {nm}[0] = ...")
            g = general[0]
            gi = g.index[0]
            tname = gi.name if isinstance(gi, N.BindIn) else gi.id
            info[nm] = (tname, push_where(g.body, g.where), bases,
                        gi if isinstance(gi, N.BindIn) else None)

        K = {}
        for m in names:
            lags = []
            for nm in names:
                t, body, _, _ = info[nm]
                for node in walk(body):
                    if isinstance(node, N.Index) and node.base == N.Name(m) and len(node.args) == 1:
                        lags.append(lag_of(node.args[0], t))
            if any(k is None or k < 1 for k in lags):
                raise CompileError(f"in coupled recurrences, '{m}' may only be read at earlier "
                                   f"steps, as {m}[t-k] with k >= 1")
            K[m] = max(lags) if lags else 1
        if len(set(K.values())) != 1:
            raise CompileError("coupled recurrences must look back the same number of steps")
        Kk = K[names[0]]

        carry0 = {}
        for m in names:
            bases = info[m][2]
            if len(bases) < Kk:
                raise CompileError(f"'{m}' needs base cases for "
                                   + ", ".join(f"{m}[{k}]" for k in range(Kk)))
            codes = [self.expr(push_where(d.body, d.where), sc) for d in bases[:Kk]]
            c = self.tmp("carry")
            self.emit(f"{c} = carry_([{', '.join(codes)}])")
            carry0[m] = c

        his = []
        for m in names:
            t, body, _, gi = info[m]
            if gi is not None:
                his.append(self.bindin_range(gi, sc)[1])
                continue
            try:
                (_, hi), = self.ranges((t,), body, sc, exclude=names)
                his.append(hi)
            except CompileError:
                pass
        if not his:
            raise CompileError(f"cannot tell how long {', '.join(names)} are: index something "
                               "with the time index in one of their equations")
        uniq = list(dict.fromkeys(his))
        T = uniq[0] if len(uniq) == 1 else f"_min({', '.join(uniq)})"

        step, carry, tpy = self.tmp("step"), self.tmp("c"), self.tmp("t")
        self.emit(f"def {step}({carry}, {tpy}):")
        outer = self.in_block(self.block.indent + 1)
        vs = {}
        for m in names:
            t, body, _, _ = info[m]
            syms = {t: Sym(tpy, "index", 0)}
            for i, mm in enumerate(names):
                syms[mm] = Sym(f"{carry}[{i}]", "rec", extra={"t": t, "K": Kk})
            code = self.expr(body, sc.child(syms))
            v = self.tmp("v")
            self.emit(f"{v} = next_({code}, {carry}[{names.index(m)}])")
            vs[m] = v
        new = ", ".join(f"jnp.concatenate([{carry}[{i}][1:], {vs[m]}[None]])"
                        for i, m in enumerate(names))
        self.emit(f"return ({new}), ({', '.join(vs[m] for m in names)})")
        fb = self.block
        self.block = outer
        self.block.lines.extend(fb.lines)

        rest = {m: self.tmp("rest") for m in names}
        self.emit(f"_, ({', '.join(rest[m] for m in names)}) = scan_({step}, "
                  f"({', '.join(carry0[m] for m in names)}), {Kk}, {T})")
        for m in names:
            py = self.py(m)
            self.emit(f"{py} = jnp.concatenate([{carry0[m]}, {rest[m]}])")
            sc.syms[m] = Sym(py, "tensor")

    def recurrence(self, name, defs, sc: Scope, py: str):
        one_definition(name, defs, CompileError)
        general = [d for d in defs if all(isinstance(i, (N.Name, N.BindIn)) for i in d.index)]
        bases = sorted((d for d in defs if d not in general), key=lambda d: int(d.index[0].text))
        g = general[0]
        gi = g.index[0]
        t = gi.name if isinstance(gi, N.BindIn) else gi.id
        body = push_where(g.body, g.where)
        lags = [lag_of(n.args[0], t) if len(n.args) == 1 else None for n in walk(body)
                if isinstance(n, N.Index) and n.base == N.Name(name)]
        if not lags or any(k is None or k < 1 for k in lags):
            raise CompileError(f"'{name}': inside its own equation, {name} may only be read at "
                               f"earlier steps ({name}[{t} - 1], {name}[{t} - 2], ...)")
        K = max(lags)
        missing = sorted(set(range(K)) - {int(d.index[0].text) for d in bases})
        if missing:
            raise CompileError(f"'{name}' looks back {K} step(s), so it needs base cases for "
                               + ", ".join(f"{name}[{k}]" for k in missing))
        carry0 = self.tmp("carry")
        base_codes = [self.expr(push_where(d.body, d.where), sc) for d in bases[:K]]
        self.emit(f"{carry0} = carry_([{', '.join(base_codes)}])")
        if isinstance(gi, N.BindIn):
            lo, hi = self.bindin_range(gi, sc)
        else:
            (lo, hi), = self.ranges((t,), body, sc, exclude=name)
        step = self.tmp("step")
        carry = self.tmp("c")
        self.emit(f"def {step}({carry}, {self.py(t)}):")
        outer = self.in_block(self.block.indent + 1)
        inner = sc.child({t: Sym(self.py(t), "index", 0),
                          name: Sym(carry, "rec", extra={"t": t, "K": K})})
        code = self.expr(body, inner)
        fb = self.block
        self.block = outer
        self.block.lines.extend(fb.lines)
        v = self.tmp("v")                   # not `v`: the equation may read a tensor of that name
        self.emit(f"    {v} = next_({code}, {carry})")
        self.emit(f"    return jnp.concatenate([{carry}[1:], {v}[None]]), {v}")
        rest = self.tmp("rest")
        self.emit(f"_, {rest} = scan_({step}, {carry0}, {K}, {hi})")
        self.emit(f"{py} = jnp.concatenate([{carry0}, {rest}])")

    # ------------------------------------------------------------------ selections

    @staticmethod
    def is_equality(c) -> bool:
        while isinstance(c, Let):
            c = c.body
        return isinstance(c, N.BinOp) and c.op == "="

    def free_index_names(self, body, sc: Scope) -> list:
        """Index names in body that nothing defines: the 'for all' indices of a constraint."""
        names, bound = set(), set()
        for n in walk(body):
            if isinstance(n, N.Index):
                names |= {a.id for a in n.args if isinstance(a, N.Name)}
            elif isinstance(n, N.Binder):
                for b in n.binds:
                    bound |= set(getattr(b, "names", ())) | {getattr(b, "name", None)}
            elif isinstance(n, N.Lambda):
                bound |= set(n.params)
        return sorted(n for n in names if n not in bound and not self.known(n, sc))

    def constraint_code(self, c, sc: Scope) -> str:
        """One constraint as a raveled residual (eq: = 0; ineq oriented <= 0).
        Free indices make it one residual per index value, on a grid."""
        sc2 = sc.child()
        while isinstance(c, Let):
            for nm, dd in group_defs(c.defs).items():
                self.local_def(nm, dd, sc2)
            c = c.body
        if not (isinstance(c, N.BinOp) and c.op in ("=", "<=", "<", ">=", ">")):
            raise CompileError(f"constraint {src(c)} must be a comparison (=, <=, >=)")
        left, right = (c.right, c.left) if c.op in (">=", ">") else (c.left, c.right)
        body = N.BinOp("-", left, right)
        free = self.free_index_names(body, sc2)
        if free:
            rs = self.ranges(tuple(free), body, sc2)
            inner = sc2.child({n: Sym(self.py(n), "index", 0) for n in free})
            f = self.function(tuple(self.py(n) for n in free), body, inner, "c")
            return f"jnp.ravel(grid({f}, {self.range_list(rs)}))"
        return f"jnp.ravel(jnp.asarray({self.expr(body, sc2)}, dtype=jnp.float64))"

    def compile_game(self, name, d):
        """A min-max game: gradient descent-ascent as one lax.scan (gda_scan)."""
        from .solvers import check_disc, nonsmooth_parts, strategy_plan
        nd = push_where(d.body, d.where)
        inner = nd.body
        py = self.py(name)
        if nd.constraints or inner.constraints:
            raise CompileError(f"'{name}': constraints in min-max games are not compiled yet")

        def one_typed(binds):
            if len(binds) != 1 or not isinstance(binds[0], N.BindType) \
                    or isinstance(binds[0].type, N.TFun):
                raise CompileError(f"'{name}': games compile with one typed tensor variable "
                                   "per player, e.g. @[x: [3]] ^[y: [3]] ...")
            b = binds[0]
            t = b.type
            dims = [self.expr(s, Scope()) for s in
                    (t.shape if isinstance(t, N.TShape) else (t.shape or ()))]
            return b, "(" + ", ".join(dims) + ("," if len(dims) == 1 else "") + ")", len(dims)

        bx, xshape, xr = one_typed(nd.binds)
        by, yshape, yr = one_typed(inner.binds)
        plan = strategy_plan(self.prog.ev, name, None)
        check_disc([], plan, name)
        if plan.method not in (None, "gda"):
            raise CompileError(f"'{name}': games compile via gda(lr, steps)")
        codes = self.via_args_code(name) or []
        lr = f"_float({codes[0]})" if codes else "0.05"
        steps = f"_int({codes[1]})" if len(codes) > 1 else "5000"
        outer_sign = 1.0 if nd.kind in ("argmin", "min") else -1.0
        xv, yv = self.py(bx.name), self.py(by.name)
        self.emit("")
        self.emit(f"# ---- {name}: min-max game, gradient descent-ascent as one lax.scan")
        self.emit(f"def {py}_objective(params, cx=CX):")
        outer_blk = self.in_block(self.block.indent + 1)
        self.emit(f"{xv} = params[{bx.name!r}]")
        self.emit(f"{yv} = params[{by.name!r}]")
        sc = Scope(None, {bx.name: Sym(xv, "tensor", xr), by.name: Sym(yv, "tensor", yr)})
        code = self.expr(inner.body, sc)
        self.emit(f"return {outer_sign} * ({code})")
        fb = self.block
        self.block = outer_blk
        self.block.lines.extend(fb.lines)
        self.emit(f"def {py}_init():")
        self.emit(f"    return {{{bx.name!r}: jnp.zeros({xshape}), {by.name!r}: jnp.zeros({yshape})}}")
        self.emit(f"def {py}_solve(params=None, seed=0):")
        self.emit(f"    params = {py}_init() if params is None else params")
        kinks = nonsmooth_parts(inner, self.prog.ev, self.prog.globals)
        kinks = f", kinks={tuple(kinks)!r}" if kinks else ""
        self.emit(f"    _f = lambda _a, _b: {py}_objective({{{bx.name!r}: _a, {by.name!r}: _b}})")
        self.emit(f"    _x, _y, _info = gda_scan(_f, params[{bx.name!r}], params[{by.name!r}], {lr}, {steps}{kinks})")
        self.emit(f"    _info['objective'] = {outer_sign} * _float(_f(_x, _y))")
        self.emit(f"    _info['violation'] = 0.0")
        self.emit(f"    return {{{bx.name!r}: _x, {by.name!r}: _y}}, _info")
        self.emit("@cached")
        self.emit(f"def {py}():")
        if nd.kind in ("argmin", "argmax"):
            self.emit(f"    return {py}_solve()[0][{bx.name!r}]")
        else:
            self.emit(f"    return {py}_solve()[1]['objective']")
        self.selections.append(name)

    def via_stages(self, name: str, plan) -> list:
        """[(method, args_code)] per chained stage (via a >> b), or a single
        entry mirroring plan.method/plan.args."""
        lines = self.prog.strategies.get(name)
        solver = lines[0].solver if lines else None

        def flat(sv):
            if isinstance(sv, N.BinOp) and sv.op == ">>":
                return flat(sv.left) + flat(sv.right)
            return [sv]

        if not (plan.stages and solver is not None):
            codes = self.via_args_code(name)
            if codes is None:
                codes = [repr(a if not hasattr(a, 'item') else a.item()) for a in plan.args]
            return [(plan.method, codes)]
        out = []
        for sv in flat(solver):
            if isinstance(sv, N.Call):
                m = sv.fn.id
                codes = [self.expr(a, Scope()) for a in sv.args]
            else:
                m, codes = sv.id, []
            m = "newton" if m == "lsq" else m
            if m == "diloco":
                im, ic = out.pop()
                ilr = ic[0] if ic else "0.01"
                isteps = ic[1] if len(ic) > 1 else "2000"
                if len(codes) == 0:
                    eta_c, mu_c, h_c = "0.7", "0.9", "100"
                elif len(codes) == 1:
                    eta_c, mu_c, h_c = "0.7", "0.9", codes[0]
                elif len(codes) == 2:
                    eta_c, mu_c, h_c = codes[0], codes[1], "100"
                else:
                    eta_c, mu_c, h_c = codes[0], codes[1], codes[2]
                w_c = str(int(plan.workers or 2))
                out.append(("diloco", [repr(im), ilr, isteps, eta_c, mu_c, h_c, w_c]))
            else:
                out.append((m, codes))
        return out

    def via_args_code(self, name: str) -> list | None:
        """The strategy line's solver arguments as compiled expressions, so a
        data name in them (via sgd(lr, 5)) stays an argument of program()
        instead of a value baked in at compile time."""
        lines = self.prog.strategies.get(name)
        solver = lines[0].solver if lines else None
        if isinstance(solver, N.Call):
            return [self.expr(a, Scope()) for a in solver.args]
        return None

    def rule_step(self, name: str, plan) -> tuple:
        """(SEL name, state count) of a strategy's step rule; it must be a
        named, deterministic SEL function so the compiled module can call it."""
        from .solvers import rule_arity
        stmt = (self.prog.strategies.get(name) or [None])[0]
        arg0 = stmt.solver.args[0] if stmt is not None and isinstance(stmt.solver, N.Call) \
            and stmt.solver.args else None
        if not isinstance(arg0, N.Name):
            raise CompileError(f"'{name}': compile a step rule as rule(step) with a named "
                               "SEL function")
        if arg0.id in self.needs_cx:
            raise CompileError(f"'{name}': a compiled step rule must be deterministic; "
                               f"'{arg0.id}' draws randomness")
        return arg0.id, rule_arity(plan.args[0], name)

    def selection_info(self, name):
        from .solvers import setup, strategy_plan
        from .values import Selection
        ev = self.prog.ev
        sel = self.prog[name]
        if not isinstance(sel, Selection):
            raise CompileError(f"'{name}' is not a selection")
        plan = strategy_plan(ev, name, None)
        with ev.mode(discovery=False, tracing=False, touched=None, uninit=None):
            pb = setup(ev, sel, plan, name)
        return sel, plan, pb

    def _selection_has_integral(self, node) -> bool:
        """True when this selection, or a definition it can reach, holds an integral."""
        trees = [node]
        for d in self.defs.values():
            for item in (d if isinstance(d, tuple) else (d,)):
                body = getattr(item, "body", None)
                if body is not None:
                    trees.append(push_where(body, getattr(item, "where", ())))
        return any(isinstance(n, N.Binder) and n.kind == "int"
                   for tree in trees for n in walk(tree))

    def compile_selection(self, name, d):
        from .solvers import FREE_METHODS, bound_rows, box_bounds, is_quadratic, nonsmooth_parts
        from .values import ChebNFn
        nd = push_where(d.body, d.where)
        if isinstance(nd.body, N.Binder) and nd.body.kind in ("min", "max") and \
                any(isinstance(b, (N.BindType, N.BindRel)) for b in nd.body.binds):
            return self.compile_game(name, d)
        sel, plan, pb = self.selection_info(name)
        node = sel.node
        py = self.py(name)
        if pb.nested_constrained:
            raise CompileError(f"'{name}': an inner selection with inequality constraints "
                               "cannot be differentiated, so it is not compiled")
        # Simple bounds are emitted as expressions over the data, never as the
        # example data's values: `st x <= cap` compiled with cap = 1 must still
        # clamp at 2.5 when the compiled program is run with cap = 2.5. The
        # structural pass (which constraints count as bounds, which positions
        # they pin) is shared with the interpreter via bound_rows; only the
        # right-hand sides differ, evaluated there, emitted here.
        bounds, eq_list, ineq_list = None, [], []
        if pb.cons:
            sized = bound_rows(pb)
            if sized is not None and box_bounds(self.prog.ev, pb) is not None:
                try:
                    size, rows = sized
                    bounds = (size, [(pos, op, self.expr(right, Scope()))
                                     for pos, op, right in rows])
                except CompileError:
                    bounds = None       # a right side the emitter cannot express
            if bounds is None:
                for c in pb.cons:
                    (eq_list if self.is_equality(c) else ineq_list).append(c)
        sc = Scope()
        var_lines, init_items, module_groups = [], [], []
        chosen = []                     # the functions this selection solves for
        starts = dict(plan.start)
        starts_ast = dict(plan.start_ast)
        sole = [g.name for g in pb.groups if g.kind in ("var", "fun")]
        if "" in starts and len(sole) == 1:
            starts[sole[0]] = starts.pop("")
        if "" in starts_ast and len(sole) == 1:
            starts_ast[sole[0]] = starts_ast.pop("")
        for g in pb.groups:
            if g.kind == "var":
                s = g.slots[0]
                pv = self.py(g.name)
                sc.syms[g.name] = Sym(pv, "tensor", len(s.shape))
                var_lines.append(f"{pv} = params[{g.name!r}]")
                if g.name in starts:
                    # emit the start as its expression: `start x: a` must read
                    # the data the compiled program is RUN with, not the data
                    # it was compiled against
                    src_code = self.expr(starts_ast[g.name], Scope()) \
                        if g.name in starts_ast else repr(
                            np.asarray(starts[g.name], dtype=np.float64).tolist())
                    init_items.append(f"{g.name!r}: jnp.broadcast_to(jnp.asarray({src_code}, "
                                      f"dtype=jnp.float64), {tuple(s.shape)!r})")
                else:
                    init_items.append(f"{g.name!r}: jnp.zeros({tuple(s.shape)!r})")
            elif g.kind == "fun":
                if g.name in starts:
                    raise CompileError(f"'{name}': start {g.name}: ... sets a function unknown, "
                                       "which is not compiled; start values compile for plain "
                                       "variables only")
                # a function unknown is a coefficient tensor plus Clenshaw evaluation
                obj = g.obj
                doms = obj.domains if isinstance(obj, ChebNFn) else [(obj.a, obj.b)]
                out = getattr(obj, "out", None)
                pv = self.py(g.name)
                sc.syms[g.name] = Sym(pv, "fn")
                var_lines.append(f"{pv} = cheb_fn(params[{g.name!r}], {doms!r}, out={out!r})")
                chosen.append(f"cheb_fn({py}_solve()[0][{g.name!r}], {doms!r}, out={out!r})")
                init_items.append(f"{g.name!r}: jnp.zeros({tuple(obj.slot.shape)!r})")
            elif g.kind in ("module", "params"):
                module_groups.append(g)
            else:
                raise CompileError(f"'{name}': {g.kind} variables are not compiled yet")
        if plan.method == "root":
            raise CompileError(f"'{name}': via root is not compiled yet; run it with sel, "
                               "or compile with via newton")
        if plan.method == "eigen":
            raise CompileError(
                f"'{name}': via eigen (a generalized eigensolve) is not "
                "compiled yet; run it with sel, or compile with via lbfgs "
                "or newton")
        self.quad_opt = plan.quad
        sign = -1.0 if node.kind == "argmax" else 1.0
        kinks = nonsmooth_parts(node, self.prog.ev, self.prog.globals)
        method = plan.method or (
            "lbfgs" if module_groups
            else "newton" if pb.x0.size <= 400
            else "newton" if not pb.cons and not kinks
            and is_quadratic(pb.F, pb.x0)
            else "lbfgs")
        if bounds is not None:
            method = "lbfgs"           # simple bounds go to L-BFGS-B
        self.emit("")
        self.emit(f"# ---- {name}: {node.kind}" + (f", solved with {plan.text}" if plan.text else ""))
        if bounds is not None:
            size, rows = bounds
            self.emit(f"_{py}_lo = np.full({size}, -np.inf)")
            self.emit(f"_{py}_hi = np.full({size}, np.inf)")
            for pos, op, code in rows:
                arr, fn = ("lo", "np.maximum") if op in (">=", ">") else ("hi", "np.minimum")
                if len(pos) and np.array_equal(pos, np.arange(pos[0], pos[-1] + 1)):
                    pos_lit = f"{int(pos[0])}:{int(pos[-1]) + 1}"
                else:
                    pos_lit = "[" + ", ".join(str(int(i)) for i in pos) + "]"
                self.emit(f"_{py}_{arr}[{pos_lit}] = {fn}(_{py}_{arr}[{pos_lit}], "
                          f"_float(np.asarray({code})))")
        smp = f", samples={plan.samples}" if plan.samples is not None else ""      # strategy `samples S`
        self.emit(f"def {py}_objective(params, cx=CX{smp}):")
        outer = self.in_block(self.block.indent + 1)
        for line in var_lines:
            self.emit(line)
        code = self.expr(node.body, sc)
        fb = self.block
        self.block = outer
        if module_groups:
            self.emit("    with use_params(params):")
            for line in fb.lines:
                self.block.lines.append("    " + line)
            self.emit(f"        return {code}")
        else:
            self.block.lines.extend(fb.lines)
            self.emit(f"    return {code}")
        for suffix, lst in (("constraints", eq_list), ("ineq", ineq_list)):
            if not lst:
                continue
            self.emit(f"def _{py}_{suffix}(params, cx=CX):")
            outer = self.in_block(self.block.indent + 1)
            for line in var_lines:
                self.emit(line)
            parts = [self.constraint_code(c, sc) for c in lst]
            self.emit(f"return jnp.concatenate([{', '.join(parts)}])")
            fb = self.block
            self.block = outer
            self.block.lines.extend(fb.lines)
        mods = []
        for g in module_groups:
            if g.kind == "module":
                mods.append(self.global_ref(g.name) if g.name in self.defs else self.py(g.name))
            else:
                refs = sorted({n.id for n in walk(node.body) if isinstance(n, N.Name)
                               and n.id in self.defs and self.def_kind(n.id) == "fn"
                               and self.defs[n.id].params is None})
                mods += [self.global_ref(r) for r in refs]
        self.emit(f"def {py}_init():")
        mod_init = f"**{{_m.id: _SCOPE[0][_m.id] for _m in modules_in({', '.join(mods)})}}, " if mods else ""
        self.emit(f"    return {{{mod_init}{', '.join(init_items)}}}")
        if method == "rule":
            step_name, nstate = self.rule_step(name, plan)
            steps = int(plan.steps) if plan.steps else 2000
            stages = [("rule", [f"{self.py(step_name)}", f"{steps}", f"{nstate}"])]
        else:
            stages = self.via_stages(name, plan)
            stages = [(m or method, codes) for m, codes in stages]
        calls = []
        for m, codes in stages:
            if m in FREE_METHODS:
                raise CompileError(f"'{name}': via {m} is not compiled yet; run the program "
                                   "with sel, or name a gradient method (newton, lbfgs, adam)")
            extra = ""
            if plan.warmup and m in ("adam", "sgd", "diloco"):
                extra += f", warmup={int(plan.warmup)}"
            if plan.decay and m in ("adam", "sgd", "diloco"):
                extra += f", decay={plan.decay!r}"
            if plan.measure:
                extra += f", measure={int(plan.measure)}"
            if kinks:
                extra += f", kinks={tuple(kinks)!r}"
            if bounds is not None:
                extra += f", bounds=(_{py}_lo, _{py}_hi)"
            if eq_list:
                extra += f", eq=_{py}_constraints"
            if ineq_list:
                extra += f", ineq=_{py}_ineq"
            if self._selection_has_integral(node):
                extra += ", integrals=True"
            args, nargs = ", ".join(codes), len(codes)
            calls.append(f"solve({m!r}, {py}_objective, {{}}, args=({args}{',' if nargs == 1 else ''}),"
                         f" seed={{}}, batch={plan.batch!r}, sign={sign}, cx=CX{extra})")
        self.emit(f"def {py}_solve(params=None, seed=0):")
        if plan.seeds and not mods:
            shapes = {g.name: tuple(g.slots[0].shape) for g in pb.groups if g.kind in ("var", "fun")}
            self.emit(f"    # multi-start: {len(plan.seeds)} random starts, keep the best")
            self.emit(f"    _best = None")
            self.emit(f"    for _s in {list(plan.seeds)!r}:")
            self.emit(f"        _key, _start = jax.random.PRNGKey(_s), {{}}")
            self.emit(f"        for _name, _shape in {shapes!r}.items():")
            self.emit(f"            _key, _k = jax.random.split(_key)")
            self.emit(f"            _start[_name] = jax.random.normal(_k, _shape)")
            self.emit(f"        _p, _info = " + calls[0].format("_start", "_s"))
            for c in calls[1:]:
                self.emit(f"        _p, _info = " + c.format("_p", "_s"))
            self.emit(f"        _score = {sign} * _info['objective'] + 1e6 * _info.get('violation', 0.0) ** 2")
            self.emit(f"        _score = _score if np.isfinite(_score) else np.inf")
            self.emit(f"        if _best is None or _score < _best[0]:")
            self.emit(f"            _best = (_score, _p, _info)")
            self.emit(f"    _, params, _info = _best")
        else:
            self.emit(f"    params = {py}_init() if params is None else params")
            for c in calls:
                self.emit(f"    params, _info = " + c.format("params", "seed"))
        if mods:
            self.emit("    _SCOPE[0].update({_k: _v for _k, _v in params.items() if _k in _SCOPE[0]})")
        self.emit(f"    return params, _info")
        self.quad_opt = None
        self.emit(f"@cached")
        self.emit(f"def {py}():")
        vals = [repr(g.name) for g in pb.groups if g.kind == "var"]
        if len(vals) == 1 and not mods:
            self.emit(f"    return {py}_solve()[0][{vals[0]}]")
        elif len(chosen) == 1 and not vals and not mods:
            self.emit(f"    return {chosen[0]}")            # its value is that function
        else:
            self.emit(f"    return {py}_solve()[0]")
        self.selections.append(name)

    def compile_iterated(self, name, defs):
        from .solvers import check_disc, strategy_plan
        ev = self.prog.ev
        plan = strategy_plan(ev, name, None)
        check_disc([], plan, name)
        general = [d for d in defs if all(isinstance(i, (N.Name, N.BindIn)) for i in d.index)][0]
        gi = general.index[0]
        if plan.method not in ("adam", "sgd", "rule") or (not plan.iterations and not isinstance(gi, N.BindIn)):
            raise CompileError(f"'{name}': iterated selections compile with  {name} via adam(lr, steps) iterations N  (or via rule(step) steps N)")
        bases = sorted((d for d in defs if d is not general), key=lambda d: int(d.index[0].text))
        t = gi.name if isinstance(gi, N.BindIn) else gi.id
        body = push_where(general.body, general.where)
        if not (isinstance(body, N.Binder) and body.kind in ("argmin", "argmax")):
            raise CompileError(f"'{name}': the step of an iterated selection must be a selection")
        if body.constraints or len(body.binds) != 1 or not isinstance(body.binds[0], N.BindType):
            raise CompileError(f"'{name}': compile iterated selections over one typed variable, e.g. @+[W: [C, K]]")
        K = max(lag_of(n.args[0], t) for n in walk(body) if isinstance(n, N.Index) and n.base == N.Name(name))
        var = body.binds[0].name
        sign = -1.0 if body.kind == "argmax" else 1.0
        if plan.method == "rule":
            step_name, nstate = self.rule_step(name, plan)
            lr, steps = None, int(plan.steps) if plan.steps else 100
        else:
            codes = self.via_args_code(name) or []
            lr, steps = (f"_float({codes[0]})", f"_int({codes[1]})") if len(codes) > 1 else ("1e-2", "100")
        py = self.py(name)
        self.emit("")
        self.emit(f"# ---- {name}: iterated {body.kind}, each step {plan.text}, {plan.iterations} iterations")
        self.emit("@cached")
        self.emit(f"def {py}():")
        outer = self.in_block(self.block.indent + 1)
        sc = Scope()
        base_codes = [self.expr(push_where(d.body, d.where), sc) for d in bases[:K]]
        self.emit(f"_carry0 = jnp.stack([{', '.join(f'jnp.asarray({c}, dtype=jnp.float64)' for c in base_codes)}])")
        self.emit(f"_shape = _carry0.shape[1:]")
        obj_py, step_py = self.tmp("obj"), self.tmp("step")    # never shadow SEL names
        self.emit(f"def {obj_py}({self.py(var)}, _carry, {self.py(t)}, cx):")
        inner_sc = sc.child({var: Sym(self.py(var), "tensor", None), t: Sym(self.py(t), "index", 0),
                             name: Sym("_carry", "rec", extra={"t": t, "K": K})})
        o2 = self.in_block(self.block.indent + 1)
        code = self.expr(body.body, inner_sc)
        fb = self.block
        self.block = o2
        self.block.lines.extend(fb.lines)
        self.emit(f"    return {code}")
        self.emit(f"def {step_py}(_carry, {self.py(t)}):")
        self.emit(f"    _cx_t = CX.push({self.py(t)})")
        self.emit(f"    _base = _cx_t.noise_key({crc('solver|' + name)})")
        self.emit(f"    _f = lambda _x, _key: {sign} * jnp.asarray({obj_py}(_x.reshape(_shape), _carry, {self.py(t)}, "
                  f"_cx_t.stochastic(_key, {plan.batch!r})), dtype=jnp.float64)")
        if plan.method == "rule":
            self.emit(f"    _x = rule_unrolled({self.py(step_name)}, {nstate}, _f, "
                      f"jnp.ravel(_carry[-1]), {steps}, _base, _shape)")
        else:
            self.emit(f"    _x = unrolled({plan.method!r}, _f, jnp.ravel(_carry[-1]), {lr}, {steps}, _base)")
        self.emit(f"    _v = _x.reshape(_shape)")
        self.emit(f"    return jnp.concatenate([_carry[1:], _v[None]]), _v")
        T = self.bindin_range(gi, sc)[1] if isinstance(gi, N.BindIn) else K + int(plan.iterations)
        self.emit(f"_, _rest = scan_({step_py}, _carry0, {K}, {T})")
        self.emit(f"return jnp.concatenate([_carry0, _rest])")
        fb = self.block
        self.block = outer
        self.block.lines.extend(fb.lines)
        self.iterated.append(name)

    # ------------------------------------------------------------------ program

    def compile(self) -> str:
        self.compute_needs_cx()
        self.block = Block(1)
        shown = {}                      # name in the program -> name in the code
        for name, m in self.modules.items():
            self.compile_module(m)
            shown[name] = self.py(name)
        self.skipped = {}
        from .evaluator import recurrence_sccs
        top_coupled = {n for scc in recurrence_sccs(self.defs) for n in scc}
        for name, d in self.defs.items():
            k = self.def_kind(name)
            top, mark = self.block, len(self.block.lines)
            self.defining = name
            try:
                if name in self.cyclic:
                    base = f" (a recurrence starts from base cases: {name}[0] = ...)" \
                        if isinstance(d, N.Def) and d.index is not None else ""
                    raise CompileError(f"'{name}' is defined in terms of itself{base}")
                if name in top_coupled:
                    raise CompileError("coupled recurrences at the top level are not compiled "
                                       "yet; put them in a where block")
                if k == "selection":
                    taken = [n for n in made(name) if self.defined(n)]
                    if taken:
                        raise CompileError(f"'{name}' compiles to {', '.join(made(name))}, and the program "
                                           f"has a '{taken[0]}' of its own; rename one of them")
                    self.compile_selection(name, d)
                    shown[name] = self.py(name)
                    shown.update(zip(made(name), made(self.py(name))))
                elif k == "iterated":
                    self.compile_iterated(name, d)
                    shown[name] = self.py(name)
                else:
                    with self.scope_of(name):
                        self.compile_global(name, d)
                    shown[name] = self.py(name)
            except (CompileError, SelError) as err:
                if self.strict:
                    raise CompileError(f"{name}: {err}") from err
                self.block = top                         # unwind any nested block
                del self.block.lines[mark:]               # and drop the partial output
                self.skipped[name] = str(err)
                # a stub under every name the compiled definition would have had
                stubs = {name: self.py(name)}
                if k == "selection":
                    stubs.update((n, py) for n, py in zip(made(name), made(self.py(name)))
                                 if not self.defined(n))
                for py in stubs.values():
                    self.emit("")
                    self.emit(f"def {py}(*args, **kwargs):")
                    self.emit(f"    raise NotImplementedError({(name + ' not compiled: ' + str(err))!r})")
                shown.update(stubs)
        cyclic = self.cycles()
        if cyclic - self.cyclic:                # known only now that every read has been seen
            again = Compiler(*self.given)
            again.cyclic = cyclic
            return again.compile()
        body = self.block.lines
        data_params = ", ".join(f"{self.py(k)}" for k in self.data)
        skipped = "".join(f"\n    {k}: {v}" for k, v in self.skipped.items())
        lines = [f'"""Generated by sel from {self.name}.sel. Readable, standalone JAX: no SEL needed to run it.'
                 + (f"\n\nNot compiled (calling these raises NotImplementedError):{skipped}" if skipped else "")
                 + '"""',
                 "import os", "", PRELUDE_SRC, "",
                 "# ===========================================================================",
                 f"# {self.name}.sel",
                 "# ===========================================================================", "",
                 f"def program(*, {data_params + ', ' if data_params else ''}seed=0, samples={self.samples}, base_dir='.'):",
                 f'    """Build every definition of {self.name}.sel; returns them in a namespace."""',
                 "    CX = Ctx(seed)"]
        lines += [f"    {self.py(k)} = {self.wrap_data(k)}" for k in self.data if self.wrap_data(k) != self.py(k)]
        lines += body
        module_values = [n for n, d in self.defs.items() if isinstance(d, N.Def) and d.params is None
                         and d.index is None and self.def_kind(n) == "fn"]
        # `top` clashes with a helper and is top_ in the code; it answers to both.
        # A python keyword is read with getattr(ns, "lambda"), or as ns.lambda_.
        shown.update({py: py for py in list(shown.values())})
        plain = [f"{m}={v}" for m, v in shown.items() if not keyword.iskeyword(m)]
        words = [f"{m!r}: {v}" for m, v in shown.items() if keyword.iskeyword(m)]
        lines += ["", "    from types import SimpleNamespace as _Namespace",
                  f"    _ns = _Namespace({', '.join(plain + ['**{' + ', '.join(words) + '}'] * bool(words))})"]
        if module_values:
            lines.append(f"    _SCOPE[0].update(init_modules(modules_in({', '.join(self.py(n) + '()' for n in module_values)}),"
                         " jax.random.PRNGKey(seed)))")
        lines += ["    return _ns", "", ""]
        lines += self.main_block()
        return "\n".join(lines) + "\n"

    def cycles(self) -> set:
        """The definitions that reach themselves through what they read."""
        out = set()
        for name in self.reads:
            seen, todo = set(), list(self.reads[name])
            while todo:
                n = todo.pop()
                if n not in seen:
                    seen.add(n)
                    todo += self.reads.get(n, ())
            if name in seen:
                out.add(name)
        return out

    def wrap_data(self, k):
        from .data import Corpus
        from .values import DataSet
        v = self.data[k]
        if isinstance(v, DataSet):
            raise CompileError(f"pass '{k}' as arrays and build the data set in SEL with data(...)")
        if isinstance(v, Corpus):
            raise CompileError(f"load '{k}' in SEL with text(...) instead of passing a corpus")
        if isinstance(v, (int, float, str)):
            return self.py(k)
        # widen small integers: SEL arithmetic is real arithmetic, and uint8
        # wraparound (SEL-14) or int32 overflow when squared (SEL-24) is never
        # what a program means; the interpreter's to_value exactly
        return f"_widen({self.py(k)})"

    def compile_module(self, m):
        py = self.py(m.name)
        sc = Scope(None, {p: Sym(self.py(p), "tensor", 0) for p in m.params})
        shapes = ", ".join(f"{d.name!r}: ({', '.join(self.expr(s, sc) for s in d.shape)},)" for d in m.decls)
        self.emit("")
        self.emit(f"def {py}({', '.join(self.py(p) for p in m.params)}):")
        self.emit(f"    def _body(_p):")
        for d in m.decls:
            sc.syms[d.name] = Sym(f"_p[{d.name!r}]", "tensor", len(d.shape))
        outer = self.in_block(self.block.indent + 2)
        code = self.expr(push_where(m.body, m.where), sc)
        fb = self.block
        self.block = outer
        self.block.lines.extend(fb.lines)
        self.emit(f"        return {code}")
        self.emit(f"    return Module({self.labels[m.name]!r}, {{{shapes}}}, _body)")

    def compile_global(self, name, d):
        py = self.py(name)
        self.emit("")
        if isinstance(d, tuple):
            self.emit("@cached")
            self.emit(f"def {py}():")
            outer = self.in_block(self.block.indent + 1)
            self.recurrence(name, d, Scope(), "_value")
            self.emit("return _value")
            fb = self.block
            self.block = outer
            self.block.lines.extend(fb.lines)
            return
        body = push_where(d.body, d.where)
        node = body
        while isinstance(node, Let):
            node = node.body
        self._defines = (name, node)    # the selection that name's via line is about
        if d.params is not None:
            sc = Scope(None, {p: Sym(self.py(p), "unknown") for p in d.params})
            extra = ("cx=CX",) if name in self.needs_cx else ()
            dk0 = self._dk
            if name in self.reaches_draw:
                extra = extra + ("_dk=()",)
                self._dk = "_dk"
            self.emit_def(py, tuple(self.py(p) for p in d.params), body, sc, index=d.index, extra_params=extra)
            self._dk = dk0
            return
        # a module (or pipeline) is built once; a tensor that reads parameters is recomputed
        uses_params = self.def_kind(name) != "fn" and (
            any(isinstance(n, N.Name) and n.id in self.defs and self.def_kind(n.id) == "fn"
                and self.defs[n.id].params is None for n in walk(body)) or
            any(isinstance(n, N.Name) and n.id in self.modules for n in walk(body)))
        if not uses_params:
            self.emit("@cached")
        self.emit(f"def {py}(cx=CX):" if uses_params else f"def {py}():")
        outer = self.in_block(self.block.indent + 1)
        if not uses_params:
            self.emit("cx = CX")
        code = self.pointwise(d, body, Scope()) if d.index is not None else self.expr(body, Scope())
        fb = self.block
        self.block = outer
        self.block.lines.extend(fb.lines)
        self.emit(f"    return {code}")

    def main_block(self):
        lines = ['if __name__ == "__main__":',
                 "    import sys, time",
                 "    arrays = dict(np.load(sys.argv[1])) if len(sys.argv) > 1 else {}",
                 "    arrays = {k: (v.item() if v.ndim == 0 else v) for k, v in arrays.items()}",
                 f"    ns = program(**{{k: arrays[k] for k in {list(self.data)!r} if k in arrays}},"
                 " base_dir=os.path.dirname(os.path.abspath(sys.argv[1])) if len(sys.argv) > 1 else '.')"]
        for s in [s for s in self.selections if s not in self.skipped]:
            lines += [f"    t = time.time(); params, info = ns.{self.py(s)}_solve()",
                      f"    print({s!r}, info, f'{{time.time() - t:.1f}} s')"]
        for s in self.iterated:
            lines += [f"    t = time.time(); v = ns.{self.py(s)}()",
                      f"    print({s!r}, 'iterates', v.shape, f'{{time.time() - t:.1f}} s')"]
        return lines


@dataclass(frozen=True)
class _Rest:
    """Internal: the remaining draws of an expectation, compiled as one function body."""
    binds: list
    body: object
    node: object

    def __hash__(self):
        return id(self)


PRELUDE_SRC = (Path(__file__).with_name("_prelude.py")).read_text()


def compile_source(source: str, data: dict | None = None, base_dir: str | None = None,
                   name: str = "program", seed: int = 0, samples: int = 64, strict: bool = False,
                   config: dict | str | None = None) -> str:
    return Compiler(source, data, base_dir, seed, samples, name, strict, config).compile()


def compile_file(path, data: dict | None = None, out=None, samples: int = 64, strict: bool = False,
                 config: dict | str | None = None) -> str:
    paths = [Path(p) for p in (path if isinstance(path, (list, tuple)) else [path])]
    path = paths[0]
    sidecar = Path(f"{path}.yaml")
    if config is None and sidecar.exists():
        config = str(sidecar)          # the sidecar shapes what gets compiled (SEL-9)
    source = "\n".join(p.read_text() for p in paths)
    code = compile_source(source, data, str(path.parent.resolve()), path.stem,
                          samples=samples, strict=strict, config=config)
    if out:
        Path(out).write_text(code)
    return code
