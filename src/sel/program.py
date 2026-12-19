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
from .values import (Builtin, DataSet, Fn, ModuleCtor, SelError, Selection, Thunk, Witness,
                     precision_scope)


def to_value(v):
    from .data import Corpus
    if isinstance(v, (DataSet, Fn, Corpus, str)):
        return v
    if callable(v):
        return Builtin(getattr(v, "__name__", "function"), v)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v
    a = np.asarray(v)
    if a.dtype.kind in "iu" and a.dtype.itemsize < 8:
        # widen int8/16/32 and uint8/16/32: SEL arithmetic is real arithmetic;
        # uint8 wraparound (X - 5, X + X) is never what a program means
        # (SEL-14), and int32 still overflows when squared -- 16-bit audio
        # samples do exactly that (SEL-24)
        a = a.astype(np.int64)
    return jnp.asarray(a)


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


def _in_own_precision(method):
    """Run a Program method in the precision the program asked for."""
    import functools

    @functools.wraps(method)
    def scoped(self, *args, **kwargs):
        with precision_scope(self._x64):
            return method(self, *args, **kwargs)
    return scoped


class Program:
    def __init__(self, source: str, data: dict | None = None, seed: int | None = None,
                 samples: int = 64, base_dir: str | None = None,
                 config: dict | str | None = None):
        self.source = source
        self.base_dir = base_dir          # where relative paths in csv("..."), images("...") start
        self.stmts = parse(source)

        # the sidecar config (prog.sel.yaml): solver settings bound to the
        # program's structure by name, never referenced from the program
        from . import config as _config
        if isinstance(config, str):
            import os
            with open(config, encoding="utf-8") as fh:
                raw, cfg_path = _config.parse_sidecar(fh.read(), os.path.basename(config)), \
                    os.path.basename(config)
        else:
            raw, cfg_path = dict(config or {}), "config"
        self.config = _config.resolve(
            raw, self.selections(),
            [s.target for s in self.stmts if isinstance(s, N.Strategy)], cfg_path)
        if seed is None:
            seed = self.config.get("seed", 0)

        self._ctor = {"data": dict(data or {}), "seed": seed, "samples": samples,
                      "config": raw}
        # `certify: f64` pairs this program with a float32 draft of itself:
        # the draft solves, this one measures the draft's answer
        certify = "certify" in self.config
        self._x64 = {None: None, "f32": certify, "f64": True}[self.config.get("dtype")]
        self._draft = None if not certify else Program(
            source, data, seed, samples, base_dir,
            config={k: v for k, v in raw.items() if k != "certify"})
        self._build(data, seed, samples)

    @_in_own_precision
    def _build(self, data, seed, samples):
        self.ev = Evaluator(self, seed)
        if "chunk" in self.config:
            self.ev.chunk = self.config["chunk"]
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
        # a data value for a name the program DEFINES is shadowed by the
        # definition -- silently, which hides real mistakes (the caller
        # thinks they changed the run; nothing changed). Say so loudly;
        # edit() is the way to replace a definition.
        defined = {st.name for st in self.stmts if isinstance(st, N.Def)}
        for name in (data or {}):
            if name in defined:
                import warnings as _w
                from .parser import SelWarning
                _w.warn(
                    f"data '{name}' is shadowed by the program's own "
                    f"definition of '{name}' and has no effect -- use "
                    f"edit({name}=...) to replace the definition",
                    SelWarning, stacklevel=3)
        # which Def each top-level name denotes: a strategy line (`fit via ...`)
        # binds to this definition, not to every selection labelled 'fit' (a
        # local where-def that shadows the name must not pick up the via line)
        self.def_origin = {n: v.node for n, v in self.globals.vars.items()
                           if isinstance(v, Thunk) and v.node is not None}
        # run() publishes solved unknowns here, an overlay the program's own
        # definitions never see: a definition means the same thing before and
        # after a solve (an implicit reduction index must not become a solved
        # scalar). Ad-hoc evaluation (p.eval, p["name"], strategy lines) reads
        # through the overlay and sees globals plus the published solutions.
        self.scope = self.globals.child()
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

    @_in_own_precision
    def __getitem__(self, name: str):
        return self.ev.lookup(self.scope, name)

    def selections(self) -> list[str]:
        """Names of top-level definitions that are selections."""
        out = []
        for s in self.stmts:
            if isinstance(s, N.Def) and s.params is None and s.index is None \
                    and isinstance(s.body, N.Binder) and s.body.kind in ("argmin", "argmax", "min", "max"):
                out.append(s.name)
        return out

    @_in_own_precision
    def run(self, name: str, via: str | None = None, start: dict | None = None) -> Witness:
        """Solve the selection called `name` (optionally with a strategy, e.g. "adam(0.01, 500)",
        and explicit starting values, e.g. start={"a": a0}).

        The solution's values become readable names in the program's scope
        (so after `fit = @ ||y - X ?w||^2`, `p.eval("X w")` works), unless
        the name is already taken by a definition or builtin."""
        v = self[name]
        if not isinstance(v, Selection):
            raise SelError(f"'{name}' is not a selection")
        origin = None
        if via is None and name in self.config["via"]:
            via, origin = self.config["via"][name], self.config["path"]
        if self._draft is not None:
            held = self._draft.run(name, via=via, start=start)
            w = self.ev.solve(v, via=via, fresh=True, start=start, held=held)
        else:
            w = self.ev.solve(v, via=via, fresh=True, start=start)
        w.via_origin = origin
        # definitions that mention this selection (or anything downstream of
        # it) may be cached with an older solution; rebind them so two names
        # for one solution cannot disagree (SEL-4)
        from .evaluator import walk
        affected = {name}
        defs = [s for s in self.stmts if isinstance(s, N.Def)]
        changed = True
        while changed:
            changed = False
            for s in defs:
                if s.name in affected:
                    continue
                if {n.id for n in walk(s.body) if isinstance(n, N.Name)} & affected:
                    affected.add(s.name)
                    changed = True
        dependent = [s for s in defs if s.name in affected and s.name != name]
        if dependent:
            self.ev.bind_defs(self.globals, dependent)
        for k, val in w.values.items():
            if "." in k:                      # module parameters keep their owner's name
                continue
            if k in self._published or not self.globals.has(k):
                self._published.add(k)
                self.scope.vars[k] = val.fn if hasattr(val, "fn") else jnp.asarray(val)
        return w

    def fn(self, name: str, grid: bool = False):
        """A SEL function as a Python callable, using the current (trained)
        parameters: model = p.fn("model"); logits = model(3). With grid=True,
        array arguments broadcast and evaluate elementwise (for plotting)."""
        import jax
        f = self[name]

        def call(*args):
            with precision_scope(self._x64):
                return here(*args)

        def here(*args):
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

    @_in_own_precision
    def eval(self, expr):
        """Evaluate an expression (source text or syntax node) in the program's scope."""
        node = parse_expr(expr) if isinstance(expr, str) else expr
        return to_python(self.ev.value(self.ev.eval(node, self.scope)))

    # ------------------------------------------------- sweep / refine / edit

    def _spawn(self, source: str | None = None, data: dict | None = None,
               seed: int | None = None) -> "Program":
        c = self._ctor
        q = Program(self.source if source is None else source,
                    {**c["data"], **(data or {})},
                    c["seed"] if seed is None else seed, c["samples"], self.base_dir,
                    config=c["config"] or None)       # the sidecar travels too (SEL-9)
        q.ev.chunk = self.ev.chunk        # the memory knob travels with the program
        return q

    def sweep(self, name: str, via: str | None = None, **axes) -> "Sweep":
        """Solve `name` once per combination of the named settings.

            s = p.sweep("fit", lr=[0.02, 0.05, 0.1], seed=range(8))
            s.objective          # array, shape (3, 8)
            s["w"]               # solutions, stacked on the sweep axes
            s.witnesses[2, 0]    # the full witness of lr=0.1, seed=0

        Each keyword names a data symbol of the program, or a plain
        constant the program defines -- a defined constant is replaced per
        value, as edit() would, since data would be shadowed by the
        definition (`seed` sweeps the program seed instead); every
        combination runs in its own fresh program, so each entry equals a
        separate `Program(source, data={...}, seed=s).run(name)` with the
        same values. Runs are sequential; results come back as labelled
        arrays."""
        import itertools
        if not axes:
            raise SelError("sweep needs at least one axis, e.g. sweep('fit', lr=[0.01, 0.1])")
        keys, vals = list(axes), [list(v) for v in axes.values()]
        for k, v in zip(keys, vals):
            if not v:
                raise SelError(f"sweep axis '{k}' is empty")
        defined = set()
        for k in keys:
            d = self.def_origin.get(k)
            if d is None or k == "seed":
                continue
            if getattr(d, "params", None) or getattr(d, "index", None) \
                    or isinstance(d, tuple):
                raise SelError(
                    f"sweep axis '{k}' names a function or recurrence "
                    f"definition; sweep replaces plain constants only")
            defined.add(k)
        shape = tuple(len(v) for v in vals)
        wits = np.empty(shape, dtype=object)

        def _literal(v):
            # the value becomes SEL source, so it must be written as a
            # SEL literal: a numpy array's str() has no commas (SEL
            # reads numbers side by side as a product), and str() of a
            # float drops digits -- repr() keeps them all (F85)
            a = np.asarray(v)
            if a.ndim == 0:
                return repr(a.item())
            return "[" + ", ".join(_literal(x) for x in a) + "]"

        for idx in itertools.product(*(range(n) for n in shape)):
            combo = dict(zip(keys, (v[j] for v, j in zip(vals, idx))))
            seed = combo.pop("seed", None)
            edits = {k: f"{k} = {_literal(combo.pop(k))}" for k in list(combo)
                     if k in defined}
            base = self.edit(**edits) if edits else self
            prog = base._spawn(data=combo, seed=None if seed is None else int(seed))
            wits[idx] = prog.run(name, via=via)
        return Sweep(name, dict(zip(keys, vals)), wits)

    def refine(self, name: str, via: str | None = None, tol: float = 1e-3,
               **ladders) -> "Refinement":
        """Solve `name` at rising resolution and report how far it moves.

            r = p.refine("area", v=[(8, 8), (14, 12), (20, 18)])
            r.resolved           # the last refinement left the objective alone
            print(r)             # the per-level table

        Each keyword names what grows: a function unknown of the selection
        (levels are its `disc ... cheb(...)` sizes, one entry per argument;
        each solve warm-starts from the previous level's coefficients,
        zero-padded), `quad` (the quadrature points), or a data symbol such
        as a mode count (levels are its values). All ladders must have the
        same length. The witness certifies only the discretised problem it
        was handed; this ladder is the check *across* discretisations --
        `resolved` means the last step moved the objective by less than
        `tol` (relative), and an under-resolved program is flagged because
        its last step still moves it."""
        import dataclasses

        from .printer import to_ascii
        if not ladders:
            raise SelError("refine needs a ladder, e.g. refine('area', v=[(8, 8), (16, 16)])")
        keys, vals = list(ladders), [list(v) for v in ladders.values()]
        L = len(vals[0])
        if any(len(v) != L for v in vals) or L < 2:
            raise SelError("refine ladders must all have the same length, at least 2")

        stmt = None
        if via is not None:
            stmt = parse(f"{name} via {via}")[0]
        elif self.strategies.get(name):
            stmt = self.strategies[name][0]
        disc_targets = {o.target for o in (stmt.options if stmt else ()) if o.key == "disc"}
        grow_disc = [k for k in keys if k in disc_targets or (k == "quad" and stmt is not None)]
        grow_data = [k for k in keys if k not in grow_disc]
        for k in grow_data:
            if not self.globals.has(k):
                raise SelError(f"refine: '{k}' is neither a disc unknown on the strategy line "
                               f"of '{name}' nor a data symbol of the program")

        wits, objectives, sol_moves, start = [], [], [None], None
        for i in range(L):
            level = dict(zip(keys, (v[i] for v in vals)))
            via_i = via
            if stmt is not None and grow_disc:
                opts = []
                for o in stmt.options:
                    if o.key == "disc" and o.target in level:
                        dims = level[o.target]
                        dims = dims if isinstance(dims, (tuple, list)) else (dims,)
                        opts.append(dataclasses.replace(
                            o, value=parse_expr(f"cheb({', '.join(str(int(d)) for d in dims)})")))
                    elif o.key == "quad" and "quad" in level:
                        opts.append(dataclasses.replace(o, value=parse_expr(str(int(level["quad"])))))
                    else:
                        opts.append(o)
                if "quad" in level and not any(o.key == "quad" for o in opts):
                    opts.append(N.Option("quad", None, parse_expr(str(int(level["quad"])))))
                via_i = to_ascii([dataclasses.replace(stmt, options=tuple(opts))]).split(" via ", 1)[1]
            prog = self._spawn(data={k: level[k] for k in grow_data})
            try:
                w = prog.run(name, via=via_i, start=start)
            except SelError as err:
                if start and "has shape" in str(err):   # a data level changed a shape under us
                    w = prog.run(name, via=via_i, start=None)
                else:
                    raise
            wits.append(w)
            objectives.append(w.objective)
            if i:
                sol_moves.append(_solution_move(wits[-2], w))
            start = _warm_start(w, {k: level[k] for k in grow_disc if k != "quad"},
                                keep_vars=not grow_data)
        moves = [abs(b - a) / (1.0 + abs(b)) for a, b in zip(objectives, objectives[1:])]
        return Refinement(name, dict(zip(keys, vals)), wits,
                          np.asarray(objectives), [None] + moves, sol_moves, tol)

    def edit(self, **replacements) -> "Program":
        """A new program with named definitions replaced, `where` blocks
        included -- no string surgery:

            p2 = p.edit(A='A[g] = R[g] - mean(R)')

        Each keyword names the definition; its value is the full replacement
        definition in SEL. The name must resolve to exactly one definition
        (missing or ambiguous names raise). The new program keeps this one's
        data, seed and samples; its source is pretty-printed, so comments
        are not carried over."""
        import dataclasses

        from .printer import to_ascii
        stmts = list(self.stmts)
        for name, text in replacements.items():
            parsed = parse(text)
            if len(parsed) != 1 or not isinstance(parsed[0], N.Def):
                raise SelError(f"edit {name}: give one definition, e.g. \"{name} = ...\"")
            new = parsed[0]
            if new.name != name:
                raise SelError(f"edit {name}: the replacement defines '{new.name}', not '{name}'")

            found = []        # (where it lives, the Def object itself)

            def scan(defs, host):
                for d in defs:
                    if isinstance(d, N.Def):
                        if d.name == name:
                            found.append((host, d))
                        scan(d.where, f"the where block of '{d.name}'")

            scan(stmts, "top level")
            if not found:
                raise SelError(f"edit: no definition named '{name}'")
            if len(found) > 1:
                # a recurrence family (th[k] and th[0]): the matching index
                # pattern picks the equation, so base cases are left alone
                exact = [fd for fd in found if repr(fd[1].index) == repr(new.index)]
                if len(exact) != 1:
                    raise SelError(f"edit: '{name}' is ambiguous -- defined at "
                                   + " and ".join(h for h, _ in found)
                                   + "; match one definition's index, e.g. "
                                   f"'{name}[k] = ...' for the general equation")
                found = exact
            target = found[0][1]

            def sub(defs):
                out = []
                for d in defs:
                    if d is target:
                        out.append(new)
                    elif isinstance(d, N.Def) and d.where:
                        out.append(dataclasses.replace(d, where=tuple(sub(d.where))))
                    else:
                        out.append(d)
                return out

            stmts = sub(stmts)
        return self._spawn(source=to_ascii(stmts))


def _warm_start(w: Witness, grown: dict, keep_vars: bool) -> dict | None:
    """The next refinement level's start: Chebyshev coefficients carried over
    (zero-padded into the grown basis -- the series is nested), tensors as
    they are when their shapes cannot have changed."""
    from .solvers import BoundFn
    start = {}
    for k, v in w.values.items():
        if "." in k:
            continue
        if isinstance(v, BoundFn):
            slot = getattr(v.fn, "slot", None)
            if slot is None:
                continue
            c = np.asarray(v.ev.store.values[slot.id])
            if k in grown:
                dims = grown[k]
                dims = tuple(int(d) for d in (dims if isinstance(dims, (tuple, list)) else (dims,)))
                if c.ndim == len(dims) + 1:         # vector-valued: keep the component axis
                    dims = (c.shape[0],) + dims
                if c.ndim != len(dims):
                    continue
                out = np.zeros(dims, dtype=c.dtype)
                sl = tuple(slice(0, min(a, b)) for a, b in zip(c.shape, dims))
                out[sl] = c[sl]
                c = out
            start[k] = c
        elif keep_vars:
            try:
                start[k] = np.asarray(v, dtype=np.float64)
            except (TypeError, ValueError):
                continue
    return start or None


def _fn_domains(fn) -> list | None:
    """The box of a Chebyshev function unknown: ChebNFn keeps .domains, the
    1-D ChebFn keeps .a and .b."""
    doms = getattr(fn, "domains", None)
    if doms is None and hasattr(fn, "a") and hasattr(fn, "b"):
        doms = [(fn.a, fn.b)]
    return doms


def _solution_move(prev: Witness, cur: Witness) -> float | None:
    """How far the solution moved between two levels: the largest relative
    change over the variables the two witnesses can compare -- tensors of one
    shape directly, function unknowns on a fixed probe grid of their box."""
    from .solvers import BoundFn
    moves = []
    for k, v in cur.values.items():
        if k not in prev.values:
            continue
        u = prev.values[k]
        if isinstance(v, BoundFn) and isinstance(u, BoundFn):
            doms = _fn_domains(v.fn)
            if doms is None or doms != _fn_domains(u.fn):
                continue
            r = np.random.default_rng(7)
            pts = [lo + (hi - lo) * r.random(256) for lo, hi in doms]
            a, b = np.asarray(u(*pts)), np.asarray(v(*pts))
            moves.append(float(np.linalg.norm(b - a) / (1.0 + np.linalg.norm(b))))
        else:
            try:
                a, b = np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64)
            except (TypeError, ValueError):
                continue
            if a.shape == b.shape:
                moves.append(float(np.linalg.norm(b - a) / (1.0 + np.linalg.norm(b))))
    return max(moves) if moves else None


class Sweep:
    """Labelled results of Program.sweep: one witness per combination."""

    def __init__(self, name: str, axes: dict, witnesses):
        self.name, self.axes, self.witnesses = name, axes, witnesses

    def _field(self, pick):
        out = np.empty(self.witnesses.shape)
        for idx in np.ndindex(self.witnesses.shape):
            v = pick(self.witnesses[idx])
            out[idx] = np.nan if v is None else v
        return out

    @property
    def objective(self):
        return self._field(lambda w: w.objective)

    @property
    def grad_norm(self):
        return self._field(lambda w: w.grad_norm)

    @property
    def violation(self):
        return self._field(lambda w: w.violation)

    @property
    def converged(self):
        out = np.empty(self.witnesses.shape, dtype=object)
        for idx in np.ndindex(self.witnesses.shape):
            out[idx] = self.witnesses[idx].converged
        return out

    def __getitem__(self, var: str):
        first = np.asarray(self.witnesses.flat[0][var])
        out = np.empty(self.witnesses.shape + first.shape, dtype=first.dtype)
        for idx in np.ndindex(self.witnesses.shape):
            out[idx] = np.asarray(self.witnesses[idx][var])
        return out

    def __repr__(self) -> str:
        axes = " x ".join(f"{k}({len(v)})" for k, v in self.axes.items())
        obj = self.objective
        n = obj.size
        conv = sum(1 for w in self.witnesses.flat if w.converged)
        return (f"sweep {self.name} over {axes}: {n} runs, objectives "
                f"{np.nanmin(obj):.6g} .. {np.nanmax(obj):.6g}, {conv}/{n} converged")


class Refinement:
    """The ladder Program.refine climbed, and whether the answer stopped moving."""

    def __init__(self, name, ladders, witnesses, objectives, moves, sol_moves, tol):
        self.name, self.ladders, self.witnesses = name, ladders, witnesses
        self.objectives, self.moves, self.solution_moves = objectives, moves, sol_moves
        self.tol = tol

    @property
    def resolved(self) -> bool:
        """Did the last refinement leave the objective where it was? A stable
        objective only counts when the last level actually solved: its
        constraints met, its witness not NOT-converged -- a ladder of failed
        solves is stable too, and says nothing."""
        w = self.witnesses[-1]
        solved = w.converged is not False and not (w.violation and w.violation > 1e-6)
        return solved and self.moves[-1] is not None and self.moves[-1] < self.tol

    def __repr__(self) -> str:
        keys = list(self.ladders)
        rows = [f"refine {self.name} over {', '.join(keys)}: {len(self.witnesses)} levels"]
        rows.append(f"  {'level':<22} {'objective':>14} {'moved':>10} {'solution moved':>16}")
        for i, w in enumerate(self.witnesses):
            level = ", ".join(f"{k}={self.ladders[k][i]}" for k in keys)
            mv = "--" if self.moves[i] is None else f"{self.moves[i]:.1e}"
            sm = "--" if self.solution_moves[i] is None else f"{self.solution_moves[i]:.1e}"
            rows.append(f"  {level:<22} {self.objectives[i]:>14.8g} {mv:>10} {sm:>16}")
        if self.resolved:
            rows.append(f"  resolved: the last refinement moved the objective by "
                        f"{self.moves[-1]:.1e} (< {self.tol:g} relative)")
        else:
            w = self.witnesses[-1]
            if w.converged is False or (w.violation and w.violation > 1e-6):
                rows.append("  NOT resolved: the last level did not cleanly solve "
                            f"(stopped on: {w.reason}) -- a stable objective over "
                            "failed solves says nothing")
            else:
                last = "" if self.moves[-1] is None else f" by {self.moves[-1]:.1e}"
                rows.append(f"  NOT resolved: the last refinement still moved the "
                            f"objective{last} (>= {self.tol:g} relative) -- keep growing "
                            + ", ".join(keys))
        return "\n".join(rows)


def load(path, data: dict | None = None, seed: int | None = None, samples: int = 64,
         config: dict | str | None | bool = None) -> Program:
    """Load a program from one file, or from several concatenated in order
    (pass a list/tuple of paths): one program, split across files the way a
    repository wants to organize it. A sidecar `<path>.yaml` next to the
    (first) file, if present, is picked up automatically (pass config=False
    to ignore it, or a path/dict to use another); the program files
    themselves never reference the sidecar. Relative data paths resolve
    beside the first file."""
    import os
    paths = list(path) if isinstance(path, (list, tuple)) else [path]
    if config is None and os.path.exists(f"{paths[0]}.yaml"):
        config = f"{paths[0]}.yaml"
    parts = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            parts.append(fh.read())
    return Program("\n".join(parts), data, seed, samples,
                   base_dir=os.path.dirname(os.path.abspath(paths[0])),
                   config=config or None)
