"""Loading and running programs.

    prog = Program(source, data={"X": X, "y": y})
    w = prog.run("fit")              # solve a selection -> Witness
    prog.eval("net x_test")          # evaluate any expression (uses solved parameters)
"""
from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from . import nodes as N
from .builtins import make_builtins
from .evaluator import Evaluator
from .parser import parse, parse_expr
from .values import (Builtin, DataSet, Fn, ModuleCtor, SelError, Selection, Witness)


def to_value(v):
    from .data import Corpus
    if isinstance(v, (DataSet, Fn, Corpus, str)):
        return v
    if callable(v):
        return Builtin(getattr(v, "__name__", "function"), v)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v
    return jnp.asarray(v)


def to_python(v):
    if isinstance(v, tuple):
        return tuple(to_python(x) for x in v)
    if isinstance(v, (Fn, DataSet, Selection, Witness)):
        return v
    return np.asarray(v)


def prelude_stmts() -> list:
    """The shipped SEL prelude (dx, dy, lap, ...), parsed once."""
    global _PRELUDE_STMTS
    if _PRELUDE_STMTS is None:
        import pathlib
        src = (pathlib.Path(__file__).with_name("prelude.sel")).read_text(encoding="utf-8")
        _PRELUDE_STMTS = parse(src)
    return _PRELUDE_STMTS


_PRELUDE_STMTS = None


class Program:
    def __init__(self, source: str, data: dict | None = None, seed: int = 0, samples: int = 64,
                 base_dir: str | None = None):
        self.source = source
        self.base_dir = base_dir          # where relative paths in csv("..."), images("...") start
        self.stmts = parse(source)
        self.ev = Evaluator(self, seed)
        self.ev.samples = self.ev.samples0 = samples
        prelude = make_builtins().child()
        self.ev.bind_defs(prelude, [s for s in prelude_stmts() if isinstance(s, N.Def)])
        self.globals = prelude.child()
        self._published: set = set()      # solution names run() has written into scope
        self.strategies: dict[str, list] = {}
        self.types: dict[str, object] = {}
        self.exprs: list = []
        for name, v in (data or {}).items():
            self.globals.vars[name] = to_value(v)
        self.ev.bind_defs(self.globals, [s for s in self.stmts if isinstance(s, N.Def)])
        for s in self.stmts:
            if isinstance(s, N.Def):
                continue
            elif isinstance(s, N.Module):
                self.globals.vars[s.name] = ModuleCtor(s, self.globals)
            elif isinstance(s, N.Strategy):
                self.strategies.setdefault(s.target, []).append(s)
            elif isinstance(s, N.TypeDecl):
                self.types[s.name] = s.type
            else:
                self.exprs.append(s.expr)

    def __getitem__(self, name: str):
        return self.ev.lookup(self.globals, name)

    def selections(self) -> list[str]:
        """Names of top-level definitions that are selections."""
        out = []
        for s in self.stmts:
            if isinstance(s, N.Def) and s.params is None and s.index is None \
                    and isinstance(s.body, N.Binder) and s.body.kind in ("argmin", "argmax", "min", "max"):
                out.append(s.name)
        return out

    def run(self, name: str, via: str | None = None, start: dict | None = None) -> Witness:
        """Solve the selection called `name` (optionally with a strategy, e.g. "adam(0.01, 500)",
        and explicit starting values, e.g. start={"a": a0}).

        The solution's values become readable names in the program's scope
        (so after `fit = @ ||y - X ?w||^2`, `p.eval("X w")` works), unless
        the name is already taken by a definition or builtin."""
        v = self[name]
        if not isinstance(v, Selection):
            raise SelError(f"'{name}' is not a selection")
        w = self.ev.solve(v, via=via, fresh=True, start=start)
        for k, val in w.values.items():
            if "." in k:                      # module parameters keep their owner's name
                continue
            if k in self._published or not self.globals.has(k):
                self._published.add(k)
                self.globals.vars[k] = val.fn if hasattr(val, "fn") else jnp.asarray(val)
        return w

    def fn(self, name: str, grid: bool = False):
        """A SEL function as a Python callable, using the current (trained)
        parameters: model = p.fn("model"); logits = model(3). With grid=True,
        array arguments broadcast and evaluate elementwise (for plotting)."""
        import jax
        f = self[name]

        def call(*args):
            if grid and isinstance(f, Fn):
                ts = [jnp.asarray(a, dtype=jnp.float64) for a in args]
                shape = jnp.broadcast_shapes(*(t.shape for t in ts))
                flat = [jnp.broadcast_to(t, shape).ravel() for t in ts]
                out = jax.vmap(lambda *p: jnp.asarray(self.ev.value(f.call(self.ev, p))))(*flat)
                return np.asarray(out).reshape(tuple(shape) + out.shape[1:])
            v = f
            for a in args:
                v = self.ev.apply(v, to_value(a))
            return to_python(self.ev.value(v))
        call.__name__ = name
        return call

    def eval(self, expr):
        """Evaluate an expression (source text or syntax node) in the program's scope."""
        node = parse_expr(expr) if isinstance(expr, str) else expr
        return to_python(self.ev.value(self.ev.eval(node, self.globals)))


def load(path, data: dict | None = None, seed: int = 0, samples: int = 64) -> Program:
    import os
    with open(path, encoding="utf-8") as fh:
        return Program(fh.read(), data, seed, samples, base_dir=os.path.dirname(os.path.abspath(path)))
