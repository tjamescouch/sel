"""Evaluator: syntax tree -> runtime values.

Three things make this more than a tree walk:

* Shape discovery. A decision variable such as `?w` starts with no shape.
  Before solving, the objective is evaluated in *discovery mode*: the first
  operation that pairs the variable with a tensor fixes its shape (`X ?w`
  gives w the shape of X's columns), the way lazily initialised layers work.
  Anything that cannot be computed yet is the poison value UNKNOWN, and
  evaluation is repeated until every variable has a shape.

* Index binders. `+[i] f(i)` gets the range of i from how i is used: the body
  is first evaluated with a Probe for i, which records the length of every
  axis it indexes; then the body is vectorised over that range with jax.vmap.

* Laziness. Selections are values that are solved only when something needs
  their witness; global definitions are evaluated on first use.
"""
from __future__ import annotations

import contextlib
import os
import zlib
from dataclasses import dataclass, fields, is_dataclass

import jax
import jax.numpy as jnp
import numpy as np

from . import nodes as N
from ._prelude import (EAGER_SCAN_FAILS, _INT32_LIMIT, _fold_ctx, _sample_rows, _take_rows,
                       div_, pow_, _noting_index,
                       holds_trace, outside_any_trace)
from .printer import to_ascii
from . import _prelude
from .values import (UNKNOWN, Builtin, ChebFn, Closure, Compose, DataSet, DerivFn, Discrete,
                     Distribution, DrawFn, Env, FanOut, Fn, LogDensity, ModuleCtor, ModuleInstance,
                     Normal, NormalFamily, Probe, ProbeOffset, Range, RecView, Scaled, SelError,
                     Selection, Slot, SlotRef, Store, Thunk, Uniform, Uninit, _unique)


@dataclass(frozen=True)
class Let:
    """Internal node: `body where defs`, scoped so defs can see lambda parameters."""
    defs: tuple
    body: object


def src(node) -> str:
    try:
        return to_ascii(node)
    except Exception:
        return type(node).__name__


def binder_bound_names(binder) -> set:
    """The names a binder's binds put in scope for its body."""
    out = set()
    for b in binder.binds:
        out |= set(getattr(b, "names", ()))
        n = getattr(b, "name", None)
        if n is not None:
            out.add(n)
    return out


def def_free_names(d) -> set:
    """Names a where-definition's body may read from the enclosing scope."""
    bound = set(d.params or ()) | {i.id for i in (d.index or ()) if isinstance(i, N.Name)} \
        | {i.name for i in (d.index or ()) if isinstance(i, N.BindIn)}
    for node in walk(d.body):
        if isinstance(node, N.Binder):
            bound |= binder_bound_names(node)
        elif isinstance(node, N.Lambda):
            bound |= set(node.params)
        elif isinstance(node, Let):
            bound |= {x.name for x in node.defs}
    return {n.id for n in walk(d.body) if isinstance(n, N.Name)} - bound


def push_where(body, where):
    """`(\\x. e) where d` means `\\x. (e where d)`: the defs may use x."""
    if not where:
        return body
    if isinstance(body, N.Lambda):
        return N.Lambda(body.params, push_where(body.body, where))
    if isinstance(body, N.Binder) and body.kind in N.SELECTION_KINDS:
        # the defs may mention the selection's variables, e.g. a trajectory x[t] driven by u
        return N.Binder(body.kind, body.binds, push_where(body.body, where), body.temp,
                        tuple(Let(tuple(where), c) for c in body.constraints), body.bare)
    if isinstance(body, N.Binder):
        # a def that mentions a name the binder binds (a draw x ~ D, an index)
        # belongs inside the body, where that name is in scope; the rest stay
        # outside so the binder's own line (a distribution, a range) can use them
        bound = binder_bound_names(body)
        inside: set = set()
        changed = True
        while changed:        # a def that uses an inside def moves inside too
            changed = False
            for d in where:
                if d.name not in inside and def_free_names(d) & (bound | inside):
                    inside.add(d.name)
                    changed = True
        inner = tuple(d for d in where if d.name in inside)
        outer = tuple(d for d in where if d.name not in inside)
        if inner:
            body = N.Binder(body.kind, body.binds, push_where(body.body, inner),
                            body.temp, body.constraints, body.bare)
        return Let(outer, body) if outer else body
    return Let(tuple(where), body)


class NeedsValues(Exception):
    """Abstract discovery met something that needs an unknown's actual value."""


def holds_tracer(d: DataSet) -> bool:
    """Data built inside a trace belongs to it and must not outlive it."""
    columns = d.pages if getattr(d, "paged", False) else (d.tokens if hasattr(d, "tokens") else d.arrays)
    return any(isinstance(a, jax.core.Tracer) for a in jax.tree_util.tree_leaves(columns))


def poison(v) -> bool:
    return v is UNKNOWN or isinstance(v, Uninit)


def has_inequalities(node) -> bool:
    """Does this selection constrain anything beyond smooth equalities?

    Equality constraints differentiate through the KKT system (solvers.py);
    inequalities still block implicit differentiation."""
    for c in node.constraints:
        while isinstance(c, Let):
            c = c.body
        if not (isinstance(c, N.BinOp) and c.op == "="):
            return True
    return any(isinstance(b, N.BindRel) and b.op != "=" for b in node.binds)


def is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def walk(node):
    """Yield every syntax node under `node` (including itself)."""
    yield node
    if is_dataclass(node):
        for f in fields(node):
            v = getattr(node, f.name)
            items = v if isinstance(v, tuple) else (v,)
            for x in items:
                if is_dataclass(x):
                    yield from walk(x)


def _is_real(v) -> bool:
    """A number or tensor that is not of a whole-number (or boolean) kind."""
    if isinstance(v, (bool, int, np.integer, np.bool_)):
        return False
    if isinstance(v, float):
        return True
    dtype = getattr(v, "dtype", None)
    return dtype is not None and jnp.issubdtype(dtype, jnp.inexact)


def grid_vmap(f, ranges: list):
    """Evaluate f(i, j, ...) over the full index grid [lo, hi) x ... with nested vmaps."""
    lo, hi = ranges[0]
    if len(ranges) == 1:
        return jax.vmap(_noting_index(f, lo, hi))(jnp.arange(lo, hi))
    return jax.vmap(_noting_index(lambda i: grid_vmap(lambda *rest: f(i, *rest), ranges[1:]),
                                  lo, hi))(jnp.arange(lo, hi))


def unprobe(v):
    if isinstance(v, Probe):
        return 0
    if isinstance(v, ProbeOffset):
        return v.k
    return v


def lag_of(arg, t: str):
    """t - k -> k (for s[t-k] inside a recurrence), else None."""
    if isinstance(arg, N.BinOp) and arg.op == "-" and arg.left == N.Name(t) \
            and isinstance(arg.right, N.Num) and arg.right.text.isdigit():
        return int(arg.right.text)
    return None


CHUNK_ROWS = 65536      # data sets larger than this are averaged in chunks
CHUNK = int(os.environ.get("SEL_CHUNK", 4096))   # rows per chunk: the peak-memory knob


def group_defs(defs) -> dict:
    """name -> one Def, or a tuple of Defs (a recurrence with base cases)."""
    groups: dict = {}
    for d in defs:
        groups.setdefault(d.name, []).append(d)
    return {k: (v[0] if len(v) == 1 else tuple(v)) for k, v in groups.items()}


def one_definition(name: str, defs, error=SelError):
    """Refuse a name that is simply defined twice. Grouping reads several
    definitions as a recurrence, and these are not one: none has an index,
    or two give the same base case (where the later one used to win)."""
    if len(defs) > 1 and not any(d.index for d in defs):
        raise error(f"'{name}' is defined {len(defs)} times; a name has one definition "
                    f"(a recurrence is the exception: one {name}[t] = ... plus base cases "
                    f"{name}[0] = ...)")
    seen = set()
    for d in defs:
        if d.index and len(d.index) == 1 and isinstance(d.index[0], N.Num) \
                and d.index[0].text.isdigit():
            k = int(d.index[0].text)
            if k in seen:
                raise error(f"'{name}[{k}]' is defined twice")
            seen.add(k)


def _whole_or_real(f, *args):
    """carry_ and next_, shared with compiled programs, refusing as sel does."""
    try:
        return f(*args)
    except ValueError as e:
        raise SelError(str(e)) from None


def recurrence_sccs(groups: dict) -> list:
    """Mutually recursive recurrences: strongly connected components (size >= 2)
    among the names defined by several equations (base cases + a general one).

    th[t] = f(om[t-1]) with om[t] = g(th[t-1]) forms one component; such a
    group is unrolled together by Evaluator.mutual_recurrence."""
    cands = sorted(name for name, d in groups.items() if isinstance(d, tuple))
    deps = {}
    for name in cands:
        refs = set()
        for d in groups[name]:
            refs |= {n.id for n in walk(push_where(d.body, d.where)) if isinstance(n, N.Name)}
        deps[name] = sorted((refs - {name}) & set(cands))
    index, low, onstack, stack, out, counter = {}, {}, set(), [], [], [0]

    def strong(v):
        index[v] = low[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        onstack.add(v)
        for w in deps[v]:
            if w not in index:
                strong(w)
                low[v] = min(low[v], low[w])
            elif w in onstack:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = []
            while True:
                w = stack.pop()
                onstack.discard(w)
                comp.append(w)
                if w == v:
                    break
            if len(comp) > 1:
                out.append(tuple(sorted(comp)))

    for v in cands:
        if v not in index:
            strong(v)
    return out


ELEMENTWISE = {"relu", "tanh", "exp", "log", "sqrt", "sigmoid", "softplus", "abs", "sin", "cos",
               "sign", "sg"}


PY_OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b,
          "/": div_, "^": pow_, "**": pow_,
          "=": lambda a, b: a == b, "!=": lambda a, b: a != b, "<": lambda a, b: a < b,
          "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}
JNP_OPS = {"+": jnp.add, "-": jnp.subtract, "*": jnp.multiply, "/": jnp.divide,
           "^": pow_, "**": pow_, "=": jnp.equal, "!=": jnp.not_equal,
           "<": jnp.less, "<=": jnp.less_equal, ">": jnp.greater, ">=": jnp.greater_equal}
REDUCE = {"sum": jnp.sum, "prod": jnp.prod, "min": jnp.min, "max": jnp.max,
          "all": jnp.all, "any": jnp.any, "lse": jax.scipy.special.logsumexp}


def contract(a, b):
    a, b = jnp.asarray(a), jnp.asarray(b)
    if a.ndim == 0 or b.ndim == 0:
        return a * b
    if a.shape == b.shape:
        # the same inner product as sum(a * b), but as a contraction: under
        # nested vmaps it stays a dot_general (one batched matmul) instead of
        # broadcasting a huge elementwise product -- attention lives on this
        return jnp.tensordot(a, b, axes=a.ndim)
    return jnp.tensordot(a, b, axes=1)


def juxtapose(a, b):
    if is_number(a) and is_number(b):
        return a * b
    a, b = jnp.asarray(a), jnp.asarray(b)
    if a.ndim == 0 or b.ndim == 0:
        return a * b
    if a.shape[-1] != b.shape[0]:
        raise SelError(f"cannot apply a tensor of shape {a.shape} to one of shape {b.shape}: "
                       f"{a.shape[-1]} != {b.shape[0]}")
    return jnp.tensordot(a, b, axes=1)


def safe_norm(x):
    s = jnp.sum(x * x)
    return jnp.where(s > 0, jnp.sqrt(jnp.where(s > 0, s, 1.0)), 0.0)


class Evaluator:
    def __init__(self, program, seed: int = 0):
        self.prog = program
        self.store = Store(seed)
        self.overrides: dict = {}
        self.discovery = False      # evaluating only to learn shapes
        self.tracing = False        # inside a function JAX is differentiating
        self.abstract = None        # in abstract discovery: the traced scalar slots are made of
        self.touched = None         # dict of slots read during discovery
        self.uninit = None          # dict of slots seen without a shape
        self.inferred = False
        self.nested_seen = False    # did the objective force an inner selection?
        self.nested_constrained = False
        self.slot_reads = 0
        self.noise_ctx: tuple = ()  # indices of enclosing data rows, for per-row randomness
        self.draw_ctx: tuple = ()   # call-site tags and index values enclosing a draw (SEL-17)
        self.noise_slots: dict = {}
        self.samples = 64           # Monte Carlo samples per expectation
        self.samples0 = None        # the program-level default, for cache safety
        self.step_key = None        # set by stochastic solvers: fresh noise and batches each step
        self.batch = None           # minibatch size for data expectations (stochastic solvers only)
        self.measure = None         # measure N: witnesses evaluate on N fixed sampled rows
        self.quad = None            # quad N: Gauss-Legendre points per axis (64 / 32 default)
        self.quad_scale = 1         # the witness re-checks integrals at double resolution
        self.grid_ok = {}           # per-integral: separable grid evaluation verified?
        self.grid_axes = set()      # ids of integration-axis arrays ('[x] takes pointwise jvp)
        self.warm_start = None      # previous iterate, for a selection inside its own recurrence
        self.warm_label = None
        self.inner_log = None       # list collecting inner witnesses for the outer one
        self.chunk = CHUNK          # rows per chunk for large averaged data sets
                                    # (SEL_CHUNK, or the sidecar config's `chunk`)

    # ---------------------------------------------------------------- state helpers

    @contextlib.contextmanager
    def mode(self, **kw):
        old = {k: getattr(self, k) for k in kw}
        for k, v in kw.items():
            setattr(self, k, v)
        try:
            yield
        finally:
            for k, v in old.items():
                setattr(self, k, v)

    @contextlib.contextmanager
    def override(self, mapping: dict):
        old = self.overrides
        self.overrides = {**old, **{s.id: v for s, v in mapping.items()}}
        try:
            yield
        finally:
            self.overrides = old

    def read(self, slot: Slot):
        self.slot_reads += 1
        if self.touched is not None:
            self.touched[slot.id] = slot
        if slot.id in self.overrides:
            return self.overrides[slot.id]
        if self.abstract is not None and slot.shape is not None:
            self.store.defer(slot)
            return jnp.broadcast_to(self.abstract, slot.shape)
        v = self.store.get(slot)
        if v is not None:
            return v
        if slot.shape is None:
            if not self.discovery:
                raise SelError(f"cannot infer the shape of '{slot.name}'; give it a type, "
                               f"e.g. @[{slot.name}: R] for a scalar or @[{slot.name}: [n]] for a vector")
            self.uninit[slot.id] = slot
            return Uninit(slot)
        return self.store.init(slot)

    def infer(self, u: Uninit, shape):
        slot = u.slot
        if slot.shape is None:
            slot.shape = tuple(int(s) for s in shape)
            self.inferred = True
            self.uninit.pop(slot.id, None)
            return self.read(slot) if self.abstract is not None else self.store.init(slot)
        return self.read(slot)

    def discover(self, fn, max_passes: int = 8) -> dict:
        """Evaluate fn in discovery mode until every decision variable has a shape.

        Only shapes are wanted, so the unknowns are first tried as abstract
        values: whatever depends on them is traced, not compiled and run one
        operation at a time. Everything else (data, grids, constants) is still
        computed for real. An objective that needs an unknown's actual value,
        as an inner selection does, is evaluated eagerly instead, and so is
        one that fails, so errors are raised by the eager path alone."""
        if (self.discovery or self.tracing or self.overrides or self.step_key is not None
                or self.store.pending is not None):
            return self._discover(fn, max_passes)
        found, pending = {}, {}

        def trace(token):
            with self.mode(abstract=token), jax.ensure_compile_time_eval():
                found["touched"] = self._discover(fn, max_passes)

        self.store.pending = pending
        try:
            jax.eval_shape(trace, jax.ShapeDtypeStruct((), jnp.zeros(()).dtype))
        except Exception:
            found.clear()
        finally:
            self.store.pending = None
        self.store.fill(pending)
        return found["touched"] if found else self._discover(fn, max_passes)

    def _discover(self, fn, max_passes: int = 8) -> dict:
        for _ in range(max_passes):
            touched, uninit = {}, {}
            with self.mode(discovery=True, touched=touched, uninit=uninit, inferred=False):
                fn()
                inferred = self.inferred
            # an inner selection may have fixed a shape the outer pass saw as unknown
            resolved = [k for k, s in uninit.items() if s.shape is not None]
            for k in resolved:
                del uninit[k]
            inferred = inferred or bool(resolved)
            if not uninit:
                return touched
            if not inferred:
                # no new evidence: fall back to default shapes (a bounded scalar, @[l >= 0])
                defaulted = [s for s in uninit.values() if s.fallback is not None]
                if not defaulted:
                    break
                for s in defaulted:
                    s.shape = tuple(s.fallback)
                    if self.abstract is not None:
                        self.store.defer(s)
                    else:
                        self.store.init(s)
        names = ", ".join(sorted({s.name for s in uninit.values()}))
        first = next(iter(uninit.values())).name
        raise SelError(f"cannot infer the shape of {names}; give it a type, "
                       f"e.g. @[{first}: R] for a scalar or @[{first}: [n]] for a vector")

    # ---------------------------------------------------------------- names

    def lookup(self, env: Env, name: str):
        e = env
        while e is not None:
            if name in e.vars:
                v = e.vars[name]
                if isinstance(v, Thunk):
                    v = self.force_thunk(e, name, v)
                return v
            e = e.parent
        # a name with no binding may be a solved unknown published by run():
        # definitions written in anticipation of the solve (P[i, j] rebuilt
        # from the duals f, g) read it as a value. Publications are only a
        # fallback, never a binding: env.has does not see them, so an implicit
        # reduction index can never become a published scalar (SEL-28)
        pub = getattr(self.prog, "scope", None)
        if pub is not None and name in pub.vars:
            return pub.vars[name]
        raise SelError(f"unknown name '{name}'")

    def published_fn(self, name: str) -> bool:
        """Does lookup's publication fallback hold a FUNCTION under this
        name? Only functions are excluded from a constraint's for-all
        names: a function can never take collocation points, so reading
        it as a value is the only meaning (the schrodinger chain). A
        published scalar or array stays shadowable -- `st u(x) >= 1 + x`
        written for all x must not become a single-point constraint
        because an earlier solve published an x (review finding F12)."""
        pub = getattr(self.prog, "scope", None)
        return pub is not None and name in pub.vars and isinstance(pub.vars[name], Fn)

    def plain_state(self) -> bool:
        """No mode is active that could make a definition's value differ from
        what a later plain evaluation would see: safe to cache by store version."""
        return (not self.discovery and not self.tracing and self.step_key is None
                and not self.overrides and self.touched is None and self.measure is None
                and self.noise_ctx == () and self.draw_ctx == ()
                and self.quad_scale == 1 and not self.grid_axes
                and (self.samples0 is None or self.samples == self.samples0))

    def _mode_key(self):
        """Everything that can change a definition's value while the store
        stays put: every evaluator mode a body can read. A thunk computes
        from its own environment, never from a referencer's index bindings,
        so the traces its value can depend on are exactly the ones these
        entries pin: the override tracers, the noise/draw contexts, the step
        key. The inner vmaps its referencers open cannot touch it, and
        where-block thunks are rebuilt per call, so row data cannot go stale
        either. Non-scalar entries (tracers, arrays) count by identity; the
        returned hold tuple keeps them alive so an id is never reused while
        a cache entry can still match it."""
        hold = []

        def pin(v):
            if v is None or type(v) in (bool, int, float, str):
                return v
            hold.append(v)
            return id(v)

        key = (self.store.values.version, self.discovery, self.tracing,
               pin(self.step_key), pin(self.touched), pin(self.measure),
               pin(getattr(self, "uninit", None)),
               pin(getattr(self, "warm_start", None)),
               tuple(sorted((k, pin(v)) for k, v in self.overrides.items())),
               tuple(pin(v) for v in self.noise_ctx),
               tuple(pin(v) for v in self.draw_ctx),
               self.quad_scale, self.samples, frozenset(self.grid_axes))
        return key, tuple(hold)

    def force_thunk(self, env: Env, name: str, t: Thunk):
        if t.running:
            raise SelError(f"'{name}' is defined in terms of itself")
        if t.cached is not None and t.cached[0] == self.store.values.version \
                and self.plain_state():
            return t.cached[1]
        key, hold = self._mode_key()
        hit = getattr(t, "trace_cached", None)
        if hit is not None and hit[0] == key:
            return hit[2]
        t.running = True
        reads = self.slot_reads
        try:
            if self.plain_state():
                # forced inside a caller's own jax.jit, a constant definition
                # would come out as that trace's tracer and be cached past it;
                # nothing in _mode_key can tell the two apart
                v = outside_any_trace(t.compute)
                if EAGER_SCAN_FAILS and holds_trace(v):
                    return v            # the enclosing trace's own: cached nowhere
            else:
                v = t.compute()
        finally:
            t.running = False
        structural = isinstance(v, (Fn, Selection)) \
            or (isinstance(v, DataSet) and not holds_tracer(v))
        plain = (not self.discovery and self.slot_reads == reads
                 and not isinstance(v, jax.core.Tracer) and not poison(v))
        # Permanent replacement is only sound in the plain state: a value
        # computed under a solve's modes (samples, quad scale, noise) is that
        # mode's value, not the definition's. Without this guard, `fit via
        # newton samples 4` left its 4-sample average bound to a global `m`
        # forever, and the under-resolution probe could not see through a
        # definition (the scaled rerun read the cached number and reported
        # converged). Mode-dependent values fall through to the mode-keyed
        # caches below.
        if structural or (plain and self.plain_state()):
            env.vars[name] = v
        elif (self.slot_reads != reads and self.plain_state() and not poison(v)
              and not isinstance(v, jax.core.Tracer)):
            # the value depends on slots (say, the scan of an iterated selection),
            # so it cannot replace the thunk -- but re-forcing it on every lookup
            # makes p.fn(...) re-solve per call; cache it until the store changes
            t.cached = (self.store.values.version, v)
        elif not poison(v):
            # a value tied to a live trace (say, a where-def tensor inside a
            # vmapped or differentiated objective) used to be rebuilt on every
            # reference, multiplying the trace by the whole reference tree --
            # ~470 rebuilds per definition on a transformer block. Cache it
            # for the exact mode that built it; the hold tuple keeps the
            # identity-pinned objects alive so the key cannot false-match
            t.trace_cached = (key, hold, v)
        return v

    def value(self, v, keep_probe: bool = False):
        """Coerce to something usable as data: selections become their witness."""
        if isinstance(v, Selection):
            if self.abstract is not None:
                raise NeedsValues     # solving takes numbers: discover() goes eager
            self.nested_seen = True
            if has_inequalities(v.node):
                self.nested_constrained = True
            if self.tracing:
                from .solvers import solve_differentiable
                return solve_differentiable(self, v)
            if self.discovery:
                try:
                    return self.solve(v).value
                except SelError:
                    return UNKNOWN
            w = self.solve(v)
            if self.inner_log is not None:
                self.inner_log.append(w)
            return w.value
        if not keep_probe:
            return unprobe(v)
        return v

    def noise_key(self, tag: str):
        """A key for one source of randomness: fixed, unless a stochastic solver supplied a step key."""
        key = self.step_key if self.step_key is not None else jax.random.PRNGKey(int(self.store.seed))
        key = jax.random.fold_in(key, zlib.crc32(tag.encode()) % (2 ** 31))
        for k in self.noise_ctx:
            key = _fold_ctx(key, k)
        return key

    def solve(self, sel: Selection, via=None, fresh: bool = False, start: dict | None = None,
              held=None):
        from .solvers import solve
        return solve(self, sel, via=via, fresh=fresh, start=start, held=held)

    def scalar(self, v, label: str):
        v = self.value(v)
        if poison(v):
            raise SelError(f"the objective of '{label}' could not be evaluated")
        a = jnp.asarray(v, dtype=jnp.float64)
        if a.shape != ():
            raise SelError(f"the objective of '{label}' has shape {a.shape}; a selection needs a scalar")
        return a

    def label(self, v, name: str, origin=None):
        if isinstance(v, Selection) and v.label is None:
            v.label = name
            v.origin = origin
        return v

    # ---------------------------------------------------------------- definitions

    def bind_defs(self, env: Env, defs) -> None:
        """Bind definitions as lazy thunks in env, grouping mutual recurrences."""
        groups = group_defs(defs)
        coupled = {}
        for scc in recurrence_sccs(groups):
            for n in scc:
                coupled[n] = scc
        # step indices of sibling recurrences: y = ys[s-1] next to ys[s] = ...
        # reads the step index s outside the only scope that binds it, which
        # would otherwise surface as a baffling "defined in terms of itself"
        rec_index = {}
        for name, group in groups.items():
            if isinstance(group, tuple):
                for d in group:
                    if d.index and len(d.index) == 1 and isinstance(d.index[0], (N.Name, N.BindIn)):
                        i = d.index[0]
                        rec_index[i.name if isinstance(i, N.BindIn) else i.id] = name
        for name, group in groups.items():
            if name in coupled:
                scc = coupled[name]
                sub = {m: groups[m] for m in scc}
                env.vars[name] = Thunk(
                    lambda n=name, s=scc, sub=sub: self.mutual_recurrence(s, sub, env)[n],
                    name, node=group)
                continue
            if not isinstance(group, tuple) and group.params is None and group.index is None:
                loose = [t for t in sorted(def_free_names(group) & set(rec_index))
                         if t not in groups and not env.has(t)]
                if loose:
                    t, rec = loose[0], rec_index[loose[0]]

                    def alias_error(nm=name, t=loose[0], rec=rec_index[loose[0]]):
                        raise SelError(
                            f"'{nm}' uses '{t}', the step index of '{rec}', outside that "
                            f"recurrence's equation; write the expression inline in the "
                            f"equation for {rec}[{t}] (e.g. {rec}[{t}-1]), or make '{nm}' "
                            f"a function of what it reads")
                    env.vars[name] = Thunk(alias_error, name)
                    continue
            env.vars[name] = Thunk(lambda g=group: self.def_value(g, env), name,
                                   node=group)

    def def_value(self, d, env: Env):
        if isinstance(d, tuple):                      # several equations for one name
            return self.recurrence(d, env)
        body = push_where(d.body, d.where)
        if d.index is not None:
            if not all(isinstance(i, (N.Name, N.BindIn)) for i in d.index):
                raise SelError(f"'{d.name}': recurrences with base cases (s[0] = ...) are not supported yet")
            if d.params is not None:
                return Closure(d.params, body, env, d.name, index=d.index, origin=d)
            return self.pointwise(d.index, body, env, d.name)
        if d.params is not None:
            return Closure(d.params, body, env, d.name, origin=d)
        return self.label(self.eval(body, env), d.name, origin=d)

    def def_index(self, items: tuple, env: Env, name: str):
        """A definition's index names, plus [lo, hi) for explicit ranges (y[i: 0..n])."""
        names, fixed = [], {}
        for i in items:
            if not isinstance(i, N.BindIn):
                names.append(i.id)
                continue
            names.append(i.name)
            dom = self.eval(i.domain, env)
            if not isinstance(dom, Range):
                raise SelError(f"'{name}[{i.name}: ...]': the range of '{i.name}' must be "
                               f"a..b, e.g. {i.name}: 0..9")
            lo, hi = self.value(dom.lo), self.value(dom.hi)
            if poison(lo) or poison(hi):
                continue
            lo, hi = int(np.asarray(lo)), int(np.asarray(hi))
            if lo != 0:
                raise SelError(f"'{name}[{i.name}: {lo}..{hi}]': the explicit range of a "
                               f"definition's index starts at 0")
            fixed[i.name] = (0, hi + 1)                  # a..b is inclusive
        return tuple(names), fixed

    def pointwise(self, items: tuple, body, env: Env, name: str):
        """y[i] = ... : build the tensor by evaluating the body for every i."""
        names, fixed = self.def_index(items, env, name)
        body = self.einstein(body, set(names), env)
        rep, ranges, vals = self.index_grid(names, body, env, fixed)
        if ranges is None:               # discovery: a shape is still unknown
            return rep
        for (lo, _), n in zip(ranges, names):
            if lo != 0:
                raise SelError(f"'{name}[{n}]' refers below index 0 (e.g. {n}-1); "
                               f"give a base case such as {name}[0] = ... to make it a recurrence")
        if vals is None:
            sizes = tuple(hi - lo for lo, hi in ranges)
            return UNKNOWN if poison(rep) else jnp.broadcast_to(jnp.asarray(rep), sizes + jnp.shape(rep))
        return vals

    def rec_head(self, g, env: Env):
        """A recurrence's index name and explicit total length (s[t: 0..T] gives T + 1), if any."""
        idx = g.index[0]
        if not isinstance(idx, N.BindIn):
            return idx.id, None
        _, fixed = self.def_index((idx,), env, g.name)
        rng = fixed.get(idx.name)
        return idx.name, (rng[1] if rng else None)

    def recurrence(self, defs: tuple, env: Env):
        """s[t] = f(s[t-1], ..., t) with base cases s[0] = ..., run as a scan."""
        one_definition(defs[0].name, defs)
        general = [d for d in defs if d.index and all(isinstance(i, (N.Name, N.BindIn)) for i in d.index)]
        bases = [d for d in defs if d not in general]
        name = defs[0].name
        if len(general) != 1 or len(general[0].index) != 1 or any(d.params is not None for d in defs):
            raise SelError(f"'{name}': a recurrence is one equation {name}[t] = ... plus base cases {name}[0] = ...")
        g = general[0]
        t, explicit = self.rec_head(g, env)
        body = push_where(g.body, g.where)
        lags = [lag_of(n.args[0], t) for n in walk(body)
                if isinstance(n, N.Index) and n.base == N.Name(name) and len(n.args) == 1]
        if not lags or any(k is None or k < 1 for k in lags):
            raise SelError(f"'{name}': inside its own equation, {name} may only be read at "
                           f"earlier steps ({name}[{t} - 1], {name}[{t} - 2], ...); a step that "
                           "reads no earlier iterate is not a recurrence")
        K = max(lags)
        base_vals = {}
        for d in bases:
            if len(d.index) != 1 or not isinstance(d.index[0], N.Num) or not d.index[0].text.isdigit():
                raise SelError(f"'{name}': base cases look like {name}[0] = ...")
            base_vals[int(d.index[0].text)] = self.value(self.eval(push_where(d.body, d.where), env))
        missing = [k for k in range(K) if k not in base_vals]
        if missing:
            raise SelError(f"'{name}' looks back {K} step(s), so it needs base cases for "
                           + ", ".join(f"{name}[{k}]" for k in range(K)))
        if any(poison(base_vals[k]) for k in range(K)):
            return UNKNOWN
        if any(isinstance(base_vals[k], Fn) for k in range(K)):
            raise SelError(f"'{name}': recurrences over function values are not supported yet; "
                           "iterate over a coefficient vector instead (@[v: [n]]), or run the "
                           "continuation from Python, one Program per step")
        carry0 = _whole_or_real(_prelude.carry_, [base_vals[k] for k in range(K)])

        if any(isinstance(n, N.Binder) and n.kind in N.SELECTION_KINDS for n in walk(body)):
            if carry0.dtype == jnp.uint32:
                raise SelError(f"'{name}': an iterated selection cannot start from an rng state")
            return self.selection_recurrence(name, t, body, env, carry0, K, explicit,
                                             origin=defs)

        probe = Probe(t)
        rep = self.value(self.eval(body, env.child({t: probe, name: RecView(name, carry0, K)})))
        T = probe.hi
        if explicit is not None:
            if T is not None and explicit > T:
                raise SelError(f"'{name}[{t}: 0..{explicit - 1}]' runs past the end of something "
                               f"its equation indexes with {t} (length {T})")
            T = explicit
        if T is None:
            raise SelError(f"cannot tell how long '{name}' is: index something with {t} in its "
                           f"equation, or give the range explicitly: {name}[{t}: 0..n] = ...")
        if self.discovery or poison(rep):
            return UNKNOWN if poison(rep) else jnp.broadcast_to(jnp.asarray(rep), (T,) + jnp.shape(rep))

        def step(carry, ti):
            v = _whole_or_real(_prelude.next_, self.value(self.eval(
                body, env.child({t: ti, name: RecView(name, carry, K)}))), carry)
            return jnp.concatenate([carry[1:], v[None]]), v

        _, rest = jax.lax.scan(step, carry0, jnp.arange(K, T))
        return jnp.concatenate([carry0, rest])

    def mutual_recurrence(self, names: tuple, groups: dict, env: Env) -> dict:
        """Coupled recurrences th[t] = f(om[t-1]), om[t] = g(th[t-1]), unrolled
        together as one scan over their shared time axis."""
        info, explicit = {}, None
        for nm in names:
            defs = groups[nm]
            defs = defs if isinstance(defs, tuple) else (defs,)
            one_definition(nm, defs)
            general = [d for d in defs if d.index and all(isinstance(i, (N.Name, N.BindIn)) for i in d.index)]
            bases = [d for d in defs if d not in general]
            if len(general) != 1 or len(general[0].index) != 1 or any(d.params is not None for d in defs):
                raise SelError(f"'{nm}': a recurrence is one equation {nm}[t] = ... "
                               f"plus base cases {nm}[0] = ...")
            g = general[0]
            t, exp = self.rec_head(g, env)
            if exp is not None:
                explicit = exp if explicit is None else min(explicit, exp)
            body = push_where(g.body, g.where)
            if any(isinstance(n, N.Binder) and n.kind in N.SELECTION_KINDS for n in walk(body)):
                raise SelError(f"'{nm}': selections inside coupled recurrences are not supported yet")
            info[nm] = (t, body, bases)

        # how far back each name is read, across every equation in the group
        K = {}
        for m in names:
            lags = []
            for nm in names:
                t, body, _ = info[nm]
                for node in walk(body):
                    if isinstance(node, N.Index) and node.base == N.Name(m) and len(node.args) == 1:
                        lags.append(lag_of(node.args[0], t))
            if any(k is None or k < 1 for k in lags):
                raise SelError(f"in coupled recurrences, '{m}' may only be read at earlier steps, "
                               f"as {m}[t-k] with k >= 1")
            K[m] = max(lags) if lags else 1
        if len(set(K.values())) != 1:
            raise SelError("coupled recurrences must look back the same number of steps; "
                           + ", ".join(f"'{m}' is read {K[m]} step(s) back" for m in names))
        Kk = K[names[0]]

        base_vals = {}
        for m in names:
            vals = {}
            for d in info[m][2]:
                if len(d.index) != 1 or not isinstance(d.index[0], N.Num) or not d.index[0].text.isdigit():
                    raise SelError(f"'{m}': base cases look like {m}[0] = ...")
                vals[int(d.index[0].text)] = self.value(self.eval(push_where(d.body, d.where), env))
            if any(k not in vals for k in range(Kk)):
                raise SelError(f"'{m}' needs base cases for "
                               + ", ".join(f"{m}[{k}]" for k in range(Kk)))
            base_vals[m] = vals
        if any(poison(base_vals[m][k]) for m in names for k in range(Kk)):
            return {m: UNKNOWN for m in names}
        carry0 = {m: _whole_or_real(_prelude.carry_, [base_vals[m][k] for k in range(Kk)])
                  for m in names}

        def views(carry):
            return {mm: RecView(mm, carry[mm], Kk) for mm in names}

        # the shared length, probed from every equation
        T, reps = None, {}
        for m in names:
            t, body, _ = info[m]
            probe = Probe(t)
            reps[m] = self.value(self.eval(body, env.child({t: probe, **views(carry0)})))
            if probe.hi is not None:
                T = probe.hi if T is None else min(T, probe.hi)
        if explicit is not None:
            T = explicit if T is None else min(T, explicit)
        if T is None:
            if self.discovery and any(poison(reps[m]) for m in names):
                return {m: UNKNOWN for m in names}
            raise SelError(f"cannot tell how long {', '.join(names)} are: index something "
                           "with the time index in one of their equations, or give a range "
                           "explicitly (name[t: 0..n] = ...)")
        if self.discovery or any(poison(reps[m]) for m in names):
            return {m: (UNKNOWN if poison(reps[m])
                        else jnp.broadcast_to(jnp.asarray(reps[m]), (T,) + jnp.shape(reps[m])))
                    for m in names}

        def step(carry, ti):
            outs = {}
            for m in names:
                t, body, _ = info[m]
                outs[m] = _whole_or_real(
                    _prelude.next_, self.value(self.eval(body, env.child({t: ti, **views(carry)}))),
                    carry[m])
            new = {m: jnp.concatenate([carry[m][1:], outs[m][None]]) for m in names}
            return new, outs

        _, rest = jax.lax.scan(step, carry0, jnp.arange(Kk, T))
        return {m: jnp.concatenate([carry0[m], rest[m]]) for m in names}

    def selection_recurrence(self, name, t, body, env, carry0, K, explicit=None,
                             origin=None):
        """th[k] = @ J(?W, th[k-1]): an iterated selection, e.g. a policy-improvement loop.

        Each step's selection is solved by its strategy (a fixed number of Adam
        or SGD steps, or Newton) warm-started from the previous iterate, and
        the whole loop compiles to one lax.scan. Randomness drawn with draw(...)
        is fixed within a step and fresh across steps.
        """
        from .solvers import check_disc, strategy_plan
        plan = strategy_plan(self, name, None)
        check_disc([], plan, name)
        if explicit is None and not plan.iterations:
            raise SelError(f"'{name}' is a recurrence of selections; say how many steps with a "
                           f"strategy line such as:  {name} via adam(0.1, 20) iterations 30, "
                           f"or an explicit range: {name}[{t}: 0..30] = ...")
        sel_node = next(n for n in walk(body)
                        if isinstance(n, N.Binder) and n.kind in N.SELECTION_KINDS)
        if any(isinstance(b, N.BindType) and isinstance(b.type, N.TFun) for b in sel_node.binds):
            raise SelError(f"'{name}': iterated selections over function unknowns are not "
                           "supported yet; iterate over a coefficient vector instead "
                           "(@[v: [n]]), or run the continuation from Python, one step at a time")
        T = explicit if explicit is not None else K + int(plan.iterations)
        # a step index that would read past the end of a schedule must fail
        # loudly here, not clamp silently inside the scan
        for nd_ in walk(body):
            if not (isinstance(nd_, N.Index) and isinstance(nd_.base, N.Name)
                    and nd_.base.id != name and len(nd_.args) == 1):
                continue
            a = nd_.args[0]
            off = 0 if a == N.Name(t) else (-(lag_of(a, t) or 0) if lag_of(a, t) else None)
            if off is None:
                continue
            try:
                base = self.value(self.eval(nd_.base, env))
            except SelError:
                continue
            if poison(base) or isinstance(base, Fn):
                continue
            size = jnp.shape(jnp.asarray(base))
            if size and T - 1 + off >= size[0]:
                raise SelError(f"'{name}' runs for steps 0..{T - 1}, but step {T - 1} reads "
                               f"{src(nd_)} and {nd_.base.id} has only {size[0]} entries")
        if self.discovery:
            return jnp.broadcast_to(carry0[-1], (T,) + carry0.shape[1:])

        def step(carry, ti):
            with self.mode(tracing=True, warm_start=carry[-1], warm_label=name,
                           noise_ctx=self.noise_ctx + (ti,)):
                v = self.eval(body, env.child({t: ti, name: RecView(name, carry, K)}))
                if isinstance(v, Selection) and v.label is None:
                    v.label = name
                    v.origin = origin
                v = jnp.asarray(self.value(v), dtype=jnp.float64)
            return jnp.concatenate([carry[1:], v[None]]), v

        _, rest = jax.lax.scan(step, carry0, jnp.arange(K, T))
        return jnp.concatenate([carry0, rest])

    def draw_key(self, site: int = 0):
        """Randomness for draw(...): fixed within a solver run, varying by context (prompt, iteration).

        Each call site folds in its own tag, so two draws in one context are
        independent samples rather than copies of each other."""
        key = jax.random.fold_in(jax.random.PRNGKey(int(self.store.seed)), 7919)
        key = jax.random.fold_in(key, int(site))
        for k in self.noise_ctx:
            key = _fold_ctx(key, k)
        for k in self.draw_ctx:
            key = _fold_ctx(key, k)
        return key

    def _draw_maps(self):
        """One syntax walk: draw sites, call-site tags, and which definition
        names can reach a draw through calls (SEL-17)."""
        if getattr(self, "_draw_tags", None) is not None:
            return
        from dataclasses import fields, is_dataclass
        sites, calls, defs = [], [], {}        # defs: name -> (bodies, called names)

        def walk(n, ctx=None):
            if isinstance(n, (tuple, list)):
                for x in n:
                    walk(x, ctx)
                return
            if not is_dataclass(n):
                return
            if isinstance(n, N.Call):
                calls.append(n)
                if isinstance(n.fn, N.Name):
                    if n.fn.id == "draw":
                        sites.append(n)
                    if ctx is not None:
                        ctx.add(n.fn.id)
            if isinstance(n, N.Def):
                inner = defs.setdefault(n.name, set())
                for f in fields(n):
                    walk(getattr(n, f.name), inner)
                return
            if isinstance(n, Let):
                for d in n.defs:
                    inner = defs.setdefault(d.name, set())
                    walk(d, inner)
                walk(n.body, ctx)
                return
            for f in fields(n):
                walk(getattr(n, f.name), ctx)

        walk(getattr(self.prog, "stmts", ()))
        reach = {n for n, called in defs.items() if "draw" in called}
        while True:
            grew = {n for n, called in defs.items() if called & reach} - reach
            if not grew:
                break
            reach |= grew
        self._draw_nodes = sites + calls              # keep the ids alive
        self._draw_tags = {id(n): i for i, n in enumerate(sites)}
        self._call_tags = {id(n): i for i, n in enumerate(calls)}
        self._draw_names = reach
        self._draw_mention: dict = {}

    def draw_site_tag(self, node) -> int:
        """The syntax-order number of a draw(...) call site in the program."""
        self._draw_maps()
        return self._draw_tags.get(id(node), 0)

    def call_site_tag(self, node) -> int:
        """The syntax-order number of any call site in the program."""
        self._draw_maps()
        return self._call_tags.get(id(node), 0)

    def mentions_draw(self, body) -> bool:
        """Whether evaluating body can reach a draw(...), directly or through
        a named definition. Memoized by node identity."""
        self._draw_maps()
        hit = self._draw_mention.get(id(body))
        if hit is None:
            hit = any(isinstance(n, N.Call) and isinstance(n.fn, N.Name)
                      and (n.fn.id == "draw" or n.fn.id in self._draw_names)
                      for n in walk(body))
            self._draw_mention[id(body)] = hit
        return hit

    def einstein(self, body, bound: set, env: Env):
        """Sum each additive term over its free indices (Einstein convention)."""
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
            # an index that happens to name a global is a fixed index, not a
            # summation. With one mention that is the natural reading (w[T]);
            # repeated, it reads as a contraction and is probably a shadowing
            # accident -- say so once (SEL-13)
            counts: dict = {}
            for node in walk(t):
                if isinstance(node, N.Index):
                    for a in node.args:
                        if isinstance(a, N.Name):
                            counts[a.id] = counts.get(a.id, 0) + 1
            for n in sorted(k for k, c in counts.items() if c >= 2 and k not in bound and env.has(k)):
                seen = getattr(self, "_einstein_warned", set())
                if (n, src(t)) in seen:
                    continue
                seen.add((n, src(t)))
                self._einstein_warned = seen
                import warnings
                from .parser import SelWarning
                warnings.warn(
                    f"the repeated index '{n}' in {src(t)} is also a defined name, so it is "
                    f"that fixed value, not summed over; rename the index if you meant "
                    f"a contraction", SelWarning, stacklevel=99)
            free = sorted({n for n in self.index_names(t) if n not in bound and not env.has(n)})
            if free:
                # the sum wraps the whole term; when the term is a call whose
                # argument holds the repeated index, that is a sum OF calls
                # (sum of relus), not a call of the sum -- say so once, like
                # the parser does for explicit reductions
                if isinstance(t, N.Call):
                    seen = getattr(self, "_einstein_warned", set())
                    key = ("wrap", src(t))
                    if key not in seen:
                        seen.add(key)
                        self._einstein_warned = seen
                        import warnings

                        from .parser import SelWarning
                        idx = ", ".join(free)
                        warnings.warn(
                            f"the repeated index '{idx}' in {src(t)} is summed around the "
                            f"whole call, giving a sum of {getattr(t.fn, 'id', 'f')}'s values; "
                            f"write (+[{idx}] ...) inside the argument if you meant to "
                            f"contract there", SelWarning, stacklevel=99)
                changed = True
                t = N.Binder("sum", tuple(N.BindVar(n) for n in free), t)
            if out is None:
                out = t if sign > 0 else N.Neg(t)
            else:
                out = N.BinOp("+" if sign > 0 else "-", out, t)
        return out if changed else body

    @staticmethod
    def index_names(expr) -> set:
        names, bound = set(), set()
        for node in walk(expr):
            if isinstance(node, N.Index):
                names |= {a.id for a in node.args if isinstance(a, N.Name)}
            elif isinstance(node, N.Binder):
                bound |= {getattr(b, "name", None) for b in node.binds}
        return names - bound

    def instantiate(self, ctor: ModuleCtor, args: tuple):
        s = ctor.stmt
        if len(args) != len(s.params):
            raise SelError(f"module '{s.name}' takes {len(s.params)} argument(s), got {len(args)}")
        env_c = ctor.env.child(dict(zip(s.params, (self.value(a) for a in args))))
        k = next(ctor.count)
        own, refs = [], {}
        for d in s.decls:
            shape = tuple(int(np.asarray(self.value(self.eval(e, env_c)))) for e in d.shape)
            slot = Slot(f"{s.name}{k}.{d.name}", shape, init="glorot", owner=f"{s.name}{k}")
            if self.abstract is not None:
                self.store.defer(slot)
            else:
                self.store.init(slot)  # eagerly, so parameters draw keys in declaration order
            own.append(slot)
            refs[d.name] = SlotRef(slot)
        inner = self.eval(push_where(s.body, s.where), env_c.child(refs))
        if not isinstance(inner, Fn):
            raise SelError(f"module '{s.name}' must evaluate to a function, e.g. \\x. W x + b")
        return ModuleInstance(f"{s.name}{k}", own, inner)

    def slots_in_env(self, body, env: Env, exclude: set) -> list:
        out = []
        for name in sorted({n.id for n in walk(body) if isinstance(n, N.Name)} - exclude):
            if not env.has(name):
                continue
            try:
                v = self.lookup(env, name)
            except SelError:
                continue
            if isinstance(v, SlotRef):
                out.append(v.slot)
            elif isinstance(v, Fn):
                out += v.slots(self)
        return _unique(out)

    # ---------------------------------------------------------------- application

    def apply(self, f, x):
        if isinstance(f, Selection):
            f = self.value(f)
        x = self.value(x)
        if isinstance(f, Builtin) and f.name == "log" and isinstance(x, Distribution):
            return LogDensity(x)                       # log D x = log-density of D at x
        if isinstance(f, Fn):
            if isinstance(f, Builtin) and f.name in ("map", "dx", "dy") and isinstance(x, Fn):
                return f.call(self, (x,))              # higher-order: map f takes f, not composes
            if isinstance(x, Fn) and not isinstance(x, NormalFamily):
                return Compose([x, f])                 # f g = f after g
            if isinstance(x, Uninit) and isinstance(f, Builtin) and f.name in ELEMENTWISE:
                return x                               # shape-preserving: keep inferring
            if poison(x) and isinstance(f, Builtin):
                return UNKNOWN
            return f.call(self, x if isinstance(x, tuple) else (x,))
        if isinstance(f, Distribution):
            return jnp.exp(f.logpdf(x)) if not poison(x) else UNKNOWN
        if isinstance(x, Fn) and not isinstance(x, NormalFamily):
            # p log p: a number or tensor juxtaposed with a function scales it pointwise
            if poison(f):
                return UNKNOWN
            if isinstance(f, (tuple, DataSet)):
                raise SelError("cannot juxtapose a tuple or data set with a function")
            return Scaled(f, x)
        if isinstance(f, (Probe, ProbeOffset)) or isinstance(x, (Probe, ProbeOffset)):
            # j s inside an index during range discovery: juxtaposition is
            # multiplication, exactly as the starred spelling evaluates
            return self.arith("*", f, x)
        if poison(f) or x is UNKNOWN:
            return UNKNOWN
        if isinstance(x, Uninit):
            fa = jnp.asarray(f)
            if fa.ndim == 0:
                return x                               # scaling keeps the shape
            x = self.infer(x, (fa.shape[-1],))
        if isinstance(f, tuple) or isinstance(x, tuple):
            raise SelError("cannot juxtapose a tuple with a tensor")
        if self.grid_axes:
            # grid mode: scalars became broadcast axes, so x (1 - x) y w(x, y)
            # is juxtaposition of grid-valued scalars -- multiply elementwise.
            # A genuine matrix product misread this way disagrees with point
            # evaluation and is rejected by the grid verification, so this is
            # safe: the worst case is a fallback, never a wrong integral.
            fa, xa = jnp.asarray(f), jnp.asarray(x)
            if fa.ndim and xa.ndim:
                try:
                    return fa * xa
                except (TypeError, ValueError):
                    pass
        return juxtapose(f, x)

    def arith(self, op: str, a, b):
        pa, pb = isinstance(a, (Probe, ProbeOffset)), isinstance(b, (Probe, ProbeOffset))
        if pa or pb:
            if op in ("+", "-") and pa and isinstance(b, int):
                base, k = (a, 0) if isinstance(a, Probe) else (a.probe, a.k)
                return ProbeOffset(base, k + b if op == "+" else k - b)
            if op == "+" and pb and isinstance(a, int):
                base, k = (b, 0) if isinstance(b, Probe) else (b.probe, b.k)
                return ProbeOffset(base, k + a)
            a, b = unprobe(a), unprobe(b)
        if a is UNKNOWN or b is UNKNOWN:
            return UNKNOWN
        if op in ("*", "/") and isinstance(a, Uninit) and jnp.ndim(b) == 0 and not isinstance(b, Uninit):
            return a                                   # scaling keeps the shape
        if op == "*" and isinstance(b, Uninit) and jnp.ndim(a) == 0 and not isinstance(a, Uninit):
            return b
        ua, ub = isinstance(a, Uninit), isinstance(b, Uninit)
        if ua and ub:
            if op in ("+", "-"):
                return a        # x + y: whatever shape the sum turns out to have, x has too
            return UNKNOWN
        if ua:
            a = self.infer(a, jnp.shape(b))
        if ub:
            b = self.infer(b, jnp.shape(a))
        if isinstance(a, (Fn, tuple)) or isinstance(b, (Fn, tuple)):
            raise SelError(f"'{op}' needs tensors on both sides")
        if op == ".":
            return contract(a, b)
        if is_number(a) and is_number(b):
            return PY_OPS[op](a, b)
        return JNP_OPS[op](a, b)

    # ---------------------------------------------------------------- expressions

    def eval(self, node, env: Env):
        method = getattr(self, "eval_" + type(node).__name__, None)
        if method is None:
            raise SelError(f"cannot evaluate {src(node)}")
        return method(node, env)

    def eval_Name(self, node, env):
        v = self.lookup(env, node.id)
        return self.read(v.slot) if isinstance(v, SlotRef) else v

    def eval_Param(self, node, env):
        if not env.has(node.name):
            raise SelError(f"?{node.name} is a decision variable, so it must appear inside a selection (@ ...)")
        return self.eval_Name(N.Name(node.name), env)

    def eval_Num(self, node, env):
        t = node.text
        return int(t) if t.isdigit() else float(t)

    def eval_Str(self, node, env):
        return node.value

    def eval_Tup(self, node, env):
        return tuple(self.eval(x, env) for x in node.items)

    def eval_Vec(self, node, env):
        if not node.items:
            raise SelError("an empty vector literal [] has no shape")
        items = [self.value(self.eval(x, env)) for x in node.items]
        if any(poison(v) for v in items):
            return UNKNOWN
        try:
            return jnp.stack([jnp.asarray(v) for v in items])
        except (TypeError, ValueError):
            raise SelError(f"the items of {src(node)} do not have one common shape") from None

    def eval_Norm(self, node, env):
        x = self.value(self.eval(node.expr, env))
        if poison(x):
            return UNKNOWN
        x = jnp.asarray(x)
        if node.sub is None:
            return safe_norm(x)
        p = float(node.sub)
        if p == 1:
            return jnp.sum(jnp.abs(x))
        return jnp.sum(jnp.abs(x) ** p) ** (1.0 / p)

    def eval_BinOp(self, node, env):
        op = node.op
        if op == "^" and isinstance(node.left, N.Norm) and node.left.sub is None \
                and node.right == N.Num("2"):
            x = self.value(self.eval(node.left.expr, env))      # ||x||^2: no square root
            return UNKNOWN if poison(x) else jnp.sum(jnp.asarray(x) ** 2)
        if op == ">>":
            a, b = self.eval(node.left, env), self.eval(node.right, env)
            if not (isinstance(a, Fn) and isinstance(b, Fn)):
                raise SelError(f"'>>' composes functions: {src(node)}")
            parts = (a.parts if isinstance(a, Compose) else [a]) + (b.parts if isinstance(b, Compose) else [b])
            return Compose(parts)
        if op == "&":
            return FanOut(self.eval(node.left, env), self.eval(node.right, env))
        if op == "..":
            return Range(self.value(self.eval(node.left, env)), self.value(self.eval(node.right, env)))
        if op in ("and", "or"):
            a, b = self.value(self.eval(node.left, env)), self.value(self.eval(node.right, env))
            if poison(a) or poison(b):
                return UNKNOWN
            return (jnp.logical_and if op == "and" else jnp.logical_or)(a, b)
        left = self.eval(node.left, env)
        if op in ("**", "^") and isinstance(left, Fn):
            n = int(np.asarray(self.value(self.eval(node.right, env))))
            if op == "**":                      # n fresh copies: re-evaluate the constructor call
                parts = [left] + [self.eval(node.left, env) for _ in range(n - 1)]
            else:                               # the same function n times (tied)
                parts = [left] * n
            return Compose(parts)
        keep = op in ("+", "-")
        a = self.value(left, keep_probe=keep)
        b = self.value(self.eval(node.right, env), keep_probe=keep)
        if op in ("^", "**") and (isinstance(a, jax.core.Tracer) or isinstance(b, jax.core.Tracer)) \
                and all(isinstance(v, (int, jax.Array, np.ndarray, np.integer)) for v in (a, b)):
            # whole ^ whole over an index: the index's range says if it fits
            return pow_(a, b, self.whole_tree(node.left, env), self.whole_tree(node.right, env))
        return self.arith(op, a, b)

    def whole_tree(self, node, env):
        """node as `whole_bounds` reads it: indices and whole constants joined
        by + - * ^. Anything else is a leaf that it will not recognise."""
        if isinstance(node, N.Num):
            return int(node.text) if node.text.isdigit() else None
        if isinstance(node, N.Neg):
            return ("neg", self.whole_tree(node.expr, env))
        if isinstance(node, N.BinOp) and node.op in ("+", "-", "*", "^"):
            return (node.op, self.whole_tree(node.left, env), self.whole_tree(node.right, env))
        if isinstance(node, N.Name):
            try:
                return self.value(self.eval(node, env))
            except SelError:
                return None
        return None

    def eval_Neg(self, node, env):
        v = self.value(self.eval(node.expr, env))
        if isinstance(v, Uninit):
            return v
        return UNKNOWN if poison(v) else -v if is_number(v) else jnp.negative(v)

    def eval_Not(self, node, env):
        v = self.value(self.eval(node.expr, env))
        return UNKNOWN if poison(v) else jnp.logical_not(v)

    def eval_App(self, node, env):
        return self.apply(self.eval(node.fn, env), self.eval(node.arg, env))

    def eval_Call(self, node, env):
        if isinstance(node.fn, N.Name) and node.fn.id == "par" and not env.has("par"):
            return self.par_fn(node, env)
        f = self.eval(node.fn, env)
        if isinstance(f, Selection):
            f = self.value(f)
            if f is UNKNOWN:        # it failed during discovery; the solve says why
                return UNKNOWN
        args = tuple(self.eval(a, env) for a in node.args)
        if isinstance(f, Builtin) and f.name == "log" and len(args) == 1 \
                and isinstance(self.value(args[0]), Distribution):
            return LogDensity(self.value(args[0]))
        if isinstance(f, Distribution) and len(args) == 1:
            return self.apply(f, args[0])
        if not isinstance(f, Fn):
            raise SelError(f"{src(node.fn)} is not a function")
        if isinstance(f, DrawFn):
            self.draw_site = self.draw_site_tag(node)      # SEL-5: per-site randomness
        if isinstance(f, Closure) and self.mentions_draw(f.body):
            # a draw inside a helper: fold this call site into the key, so two
            # calls of the helper are independent samples, not copies (SEL-17)
            with self.mode(draw_ctx=self.draw_ctx + (self.call_site_tag(node),)):
                return f.call(self, args)
        return f.call(self, args)

    def par_fn(self, node, env):
        """par(n, f): a special form -- f is re-evaluated n times so each copy
        gets fresh parameters, the way f ** n does for sequential copies."""
        from .values import ParFn
        if len(node.args) != 2:
            raise SelError("par(n, f) takes a count and a function, e.g. par(4, attn(dm, dk))")
        n = self.value(self.eval(node.args[0], env))
        if poison(n):
            return UNKNOWN
        n = int(np.asarray(n))
        if n < 1:
            raise SelError(f"par(n, f) needs n >= 1, got {n}")
        parts = [self.eval(node.args[1], env) for _ in range(n)]
        if not all(isinstance(p, Fn) for p in parts):
            raise SelError(f"par(n, f): {src(node.args[1])} must be a function or module")
        return ParFn(parts)

    def whole_by_floor(self, node, env) -> bool:
        """Is this real-valued subscript whole by construction: floor(...),
        or sums, differences and products of that and whole numbers?"""
        if isinstance(node, N.Call) and node.fn == N.Name("floor"):
            return True
        if isinstance(node, N.Neg):
            return self.whole_by_floor(node.expr, env)
        if isinstance(node, N.BinOp) and node.op in ("+", "-", "*"):
            return self.whole_by_floor(node.left, env) and self.whole_by_floor(node.right, env)
        if isinstance(node, N.App):                     # 2 floor(x): a product
            return self.whole_by_floor(node.fn, env) and self.whole_by_floor(node.arg, env)
        try:
            v = self.value(self.eval(node, env))
        except SelError:
            return False
        return not poison(v) and not isinstance(v, (Fn, tuple, Range)) and not _is_real(v)

    def eval_Index(self, node, env):
        raw = self.eval(node.base, env)
        if isinstance(raw, RecView):
            t = next((n.left.id for n in node.args if isinstance(n, N.BinOp)
                      and isinstance(n.left, N.Name)), None)
            k = lag_of(node.args[0], t) if len(node.args) == 1 and t else None
            if k is None or k > raw.K:
                raise SelError(f"inside its own equation, '{raw.name}' may only be read as {raw.name}[t-k]")
            off = self.eval(node.args[0], env)          # registers t >= k on a probe
            if isinstance(off, ProbeOffset):
                off.probe.lo = max(off.probe.lo, -off.k)
            return raw.carry[raw.K - k]
        b = self.value(raw)
        FULL = object()                             # u[1..3, :]: ':' keeps the axis whole
        idx = [FULL if isinstance(a, N.All) else self.eval(a, env) for a in node.args]
        if poison(b):
            return UNKNOWN
        if isinstance(b, (Fn, tuple)):
            raise SelError(f"{src(node.base)} cannot be indexed")
        b = jnp.asarray(b)
        if len(idx) > b.ndim:
            if isinstance(raw, Selection) and raw.node.kind in ("min", "max"):
                which, arg = (("maximum", "@+ (argmax)") if raw.node.kind == "max"
                              else ("minimum", "@ (argmin)"))
                raise SelError(f"{src(node)}: '{src(node.base)}' is the {which} VALUE of its "
                               f"selection, a scalar; to select the {which[:5]}izing variables, "
                               f"write the selection with {arg} instead")
            raise SelError(f"{src(node)}: {len(idx)} indices for a tensor of shape {b.shape}")
        out = []
        for k, v in enumerate(idx):
            if v is FULL:
                out.append(slice(None))
                continue
            if isinstance(v, (Probe, ProbeOffset)):
                probe, off = (v, 0) if isinstance(v, Probe) else (v.probe, v.k)
                probe.record(b.shape[k], off)
                out.append(0)
                continue
            v = self.value(v)
            if poison(v):
                return UNKNOWN
            if isinstance(v, Range):                 # A[0..3]: rows 0 to 3 inclusive
                lo_i, hi_i = int(np.asarray(v.lo)), int(np.asarray(v.hi))
                if lo_i < -b.shape[k] or hi_i >= b.shape[k]:
                    raise SelError(f"{src(node)}: the slice {lo_i}..{hi_i} runs past "
                                   f"axis {k}, which has {b.shape[k]} entries")
                # normalise negative bounds first: v[-3..-1] is the last three
                # entries, and slice(-3, -1 + 1) would be empty (SEL-14)
                if lo_i < 0:
                    lo_i += b.shape[k]
                if hi_i < 0:
                    hi_i += b.shape[k]
                if hi_i < lo_i:
                    raise SelError(f"{src(node)}: the slice runs backwards -- it covers "
                                   f"rows {lo_i} to {hi_i} of axis {k}")
                out.append(slice(lo_i, hi_i + 1))
                continue
            # a subscript is a whole number. A real one used to be cut to its
            # whole part without a word (v[u[k]] with u = 0.5 read v[0], and
            # v[x] for an unknown x had a gradient of zero); floor(...) is how
            # a program says it means that.
            if _is_real(v):
                arg = node.args[k]
                if not self.whole_by_floor(arg, env):
                    raise SelError(f"{src(node)}: a subscript must be a whole number, and "
                                   f"{src(arg)} is real; write floor({src(arg)}) to round it down")
                v = int(v) if is_number(v) else jnp.asarray(v).astype(jnp.int32)
            # a concrete index past the end would silently clamp (JAX gather
            # semantics); raise instead. Traced indices stay unchecked.
            if is_number(v) or (not isinstance(v, jax.core.Tracer) and jnp.ndim(v) == 0):
                vi = int(np.asarray(v))
                if vi >= b.shape[k] or vi < -b.shape[k]:
                    raise SelError(f"{src(node)}: index {vi} is out of bounds for "
                                   f"axis {k}, which has {b.shape[k]} entries")
            out.append(v if is_number(v) else jnp.asarray(v).astype(jnp.int32))
        return b[tuple(out)]

    def eval_Deriv(self, node, env):
        f = self.eval(node.expr, env)
        if not isinstance(f, Fn):
            raise SelError(f"' takes the derivative of a function; for a gradient write '[x] f: {src(node)}")
        return DerivFn(f)

    def eval_Lambda(self, node, env):
        return Closure(node.params, node.body, env)

    def eval_Let(self, node, env):
        env2 = env.child()
        self.bind_defs(env2, node.defs)
        return self.eval(node.body, env2)

    # ---------------------------------------------------------------- binders

    def eval_Binder(self, node, env):
        k = node.kind
        if k in ("argmin", "argmax"):
            return Selection(node, env)
        if k in ("min", "max") and self.is_continuous(node, env):
            return Selection(node, env)
        if k == "soft":
            return self.soft(node, env)
        if k in REDUCE:
            return self.reduce(node, env)
        if k == "E":
            return self.expect(node.binds, node.body, env)
        if k == "int":
            return self.integrate(node, env)
        if k == "grad":
            return self.gradient(node, env)
        raise SelError(f"unsupported binder {k}")

    def is_continuous(self, node, env) -> bool:
        for b in node.binds:
            if isinstance(b, (N.BindType, N.BindRel)):
                return True
            if isinstance(b, N.BindVar) and env.has(b.name):
                v = self.lookup(env, b.name)
                if isinstance(v, Fn) and v.slots(self):
                    return True
        return False

    def index_vars(self, node) -> tuple:
        names = []
        for b in node.binds:
            if not isinstance(b, N.BindVar):
                raise SelError(f"{src(node)}: '{src(b)}' -- index binders take plain names whose "
                               "range comes from what they index")
            names.append(b.name)
        return tuple(names)

    def index_grid(self, names: tuple, body, env: Env, fixed: dict | None = None):
        """(value at a representative index, [(lo, hi)] per index, full grid or None in discovery).

        `fixed` gives explicit [lo, hi) ranges for indices bound as i: a..b."""
        fixed = fixed or {}
        probes = {n: Probe(n) for n in names}
        rep = self.value(self.eval(body, env.child(probes)))
        if self.discovery and poison(rep) \
                and any(p.hi is None and n not in fixed for n, p in probes.items()):
            return rep, None, None              # e.g. indexing a variable whose shape is not known yet
        sizes = []
        for n in names:
            p = probes[n]
            p.check(src(body))
            if n in fixed:
                lo, hi = fixed[n]
                if p.hi is not None and hi > p.hi:
                    raise SelError(f"index '{n}' runs to {hi - 1}, past the end of something "
                                   f"it indexes in {src(body)} (length {p.hi})")
                if lo < p.lo:
                    raise SelError(f"index '{n}' starts at {lo} but {src(body)} needs {n} >= {p.lo}")
            else:
                lo, hi = p.lo, p.hi
                if hi is None:
                    err = SelError(f"cannot tell the range of index '{p.name}' in {src(body)}: "
                                   f"use it to index a tensor, or give it a range ({p.name}: 0..n)")
                    err.index_range = p.name     # a constraint retries this as collocation;
                    raise err                    # any other failure must surface as itself
            if hi <= lo:
                raise SelError(f"index '{n}' has an empty range in {src(body)}")
            sizes.append((lo, hi))
        if self.discovery or poison(rep):
            return rep, sizes, None

        rows_draw = self.mentions_draw(body)

        def f(*idx):
            # a draw in an indexed definition: fold the index values into the
            # key, so each row gets its own samples (SEL-17)
            ctx = self.draw_ctx + tuple(idx) if rows_draw else self.draw_ctx
            with self.mode(draw_ctx=ctx):
                v = self.value(self.eval(body, env.child(dict(zip(names, idx)))))
            if isinstance(v, (Fn, tuple)) or poison(v):
                raise SelError(f"{src(body)} must be a tensor for every index")
            return jnp.asarray(v)

        return rep, sizes, grid_vmap(f, sizes)

    def free_indices(self, expr, env: Env) -> tuple:
        """Names used only as indices and bound nowhere: the 'for all' indices of a constraint."""
        return tuple(sorted(n for n in self.index_names(expr) if not env.has(n)))

    def free_names(self, expr, env: Env) -> tuple:
        """Every name in expr bound neither inside it nor in env -- in a
        constraint, the 'for all' variables (continuous ones included). A
        published FUNCTION is a value, never a for-all variable: a constraint
        chaining on an earlier solve (st int u1(x) u0(x) = 0) reads u0 through
        lookup's fallback, exactly as an objective does. Published scalars
        and arrays stay for-all-shadowable (F12), and free_indices stays
        blind to publications, so SEL-28's protection of implicit reduction
        indices is untouched."""
        bound: set = set()
        for node in walk(expr):
            if isinstance(node, N.Binder):
                for b in node.binds:
                    bound |= set(getattr(b, "names", ())) | {getattr(b, "name", None)}
            elif isinstance(node, N.Lambda):
                bound |= set(node.params)
            elif isinstance(node, Let):
                bound |= {d.name for d in node.defs}
        return tuple(sorted({n.id for n in walk(expr) if isinstance(n, N.Name)
                             and n.id not in bound and not env.has(n.id)
                             and not self.published_fn(n.id)}))

    def binder_ranges(self, node, env):
        """Index binder names, plus explicit [lo, hi) ranges for i: a..b binds."""
        names, fixed = [], {}
        for b in node.binds:
            if isinstance(b, N.BindVar):
                names.append(b.name)
            elif isinstance(b, N.BindIn):
                dom = self.eval(b.domain, env)
                if not isinstance(dom, Range):
                    raise SelError(f"{src(node)}: '{b.name}' needs a range, e.g. {b.name}: 0..9")
                names.append(b.name)
                lo, hi = self.value(dom.lo), self.value(dom.hi)
                if not (poison(lo) or poison(hi)):      # a..b is inclusive, like A[a..b]
                    fixed[b.name] = (int(np.asarray(lo)), int(np.asarray(hi)) + 1)
            else:
                raise SelError(f"{src(node)}: '{src(b)}' -- index binders take plain names "
                               "or explicit ranges i: a..b")
        return tuple(names), fixed

    def reduce(self, node, env):
        names, fixed = self.binder_ranges(node, env)
        rep, sizes, vals = self.index_grid(names, node.body, env, fixed)
        if vals is None:
            return rep
        return REDUCE[node.kind](vals, axis=tuple(range(len(names))))

    def soft(self, node, env):
        names, fixed = self.binder_ranges(node, env)
        if len(names) != 1:
            raise SelError(f"soft selection over one index at a time: {src(node)}")
        temp = 1.0 if node.temp is None else self.value(self.eval(node.temp, env))
        rep, sizes, vals = self.index_grid(names, node.body, env, fixed)
        if vals is None:
            n = sizes[0][1] - sizes[0][0]
            return Discrete(jnp.ones(n) / n)
        if vals.ndim != 1:
            raise SelError(f"soft selection needs a scalar score for each outcome: {src(node)}")
        lo, hi = sizes[0]
        return Discrete(jax.nn.softmax(-vals / temp), jnp.arange(lo, hi) if lo else None)

    def expect(self, binds: tuple, body, env: Env):
        if not binds:
            return self.value(self.eval(body, env))
        b, rest = binds[0], binds[1:]
        if not isinstance(b, N.BindDraw):
            raise SelError(f"E[...] takes draws such as x ~ D, not '{src(b)}'")
        dist = self.value(self.eval(b.dist, env))
        if isinstance(dist, NormalFamily):
            dist = Normal(0.0, 1.0, None)              # bare N: standard normal, shape from use
        if poison(dist):
            return UNKNOWN

        def inner(bound: dict):
            return self.expect(rest, body, env.child(bound))

        def one(value):
            if b.tupled:
                if not isinstance(value, tuple) or len(value) != len(b.names):
                    raise SelError(f"pattern ({', '.join(b.names)}) does not match what is drawn")
                return dict(zip(b.names, value))
            return {b.names[0]: value}

        if isinstance(dist, DataSet):
            def bind_row(rows):
                if b.tupled:
                    if len(b.names) != len(rows):
                        raise SelError(f"pattern ({', '.join(b.names)}) does not match "
                                       f"{len(rows)} data column(s)")
                    return dict(zip(b.names, rows))
                return {b.names[0]: rows[0] if len(rows) == 1 else tuple(rows)}

            if self.discovery:
                return inner(bind_row(dist.first()))

            def per_row(k, *rows):
                with self.mode(noise_ctx=self.noise_ctx + (k,)):
                    return jnp.asarray(self.value(inner(bind_row(rows))))

            if self.step_key is not None and self.batch and self.batch < dist.n:
                # stochastic solvers: a fresh minibatch each step
                idx = _sample_rows(dist, self.noise_key(f"batch|{src(body)}"), int(self.batch))
            elif self.measure and self.measure < dist.n:
                # measure N: a FIXED subsample, so the measured objective is deterministic;
                # chunked like the full path, so memory stays bounded for any N
                key = jax.random.fold_in(self.noise_key(f"batch|{src(body)}"), 1217)
                idx = _sample_rows(dist, key, int(self.measure))
                if int(self.measure) > self.chunk:
                    return jnp.mean(jax.lax.map(jax.checkpoint(lambda k: per_row(k, *_take_rows(dist, k))), idx,
                                                batch_size=self.chunk), axis=0)
            else:
                if dist.n >= _INT32_LIMIT:
                    raise SelError(f"data set has {dist.n:,} rows (>= 2^31): "
                                   "add 'measure N' to the via line to judge the "
                                   "answer on N sampled rows; 'batch B' only sets how "
                                   "many rows each training step reads")
                idx = jnp.arange(dist.n)
                if dist.n > CHUNK_ROWS:      # bound memory: chunks, recomputed in the backward pass
                    return jnp.mean(jax.lax.map(jax.checkpoint(lambda k: per_row(k, *_take_rows(dist, k))), idx,
                                                batch_size=self.chunk), axis=0)
            return jnp.mean(jax.vmap(per_row)(idx, *_take_rows(dist, idx)), axis=0)

        if isinstance(dist, Discrete):
            n = jnp.shape(dist.probs)[0]
            if self.discovery:
                return inner(one(dist.value_at(0)))
            vals = jax.vmap(lambda j: jnp.asarray(self.value(inner(one(dist.value_at(j))))))(jnp.arange(n))
            return jnp.tensordot(dist.probs, vals, axes=(0, 0))

        if isinstance(dist, (Normal, Uniform)):
            if b.tupled:
                raise SelError("draw a continuous variable into a single name")
            shape = dist.shape
            if shape is None:                           # bare N: learn the shape from use
                # keyed on the shapes of the body's free names too, so one
                # call's learned shape is never reused for a differently
                # shaped argument (SEL-6)
                key = (src(body), b.names[0], src(b.dist),
                       self._binding_fingerprint(body, env, b.names))
                slot = self.noise_slots.setdefault(key, Slot(b.names[0]))
                if slot.shape is None and not self.discovery:
                    # evaluated outside any selection: learn the shape now
                    self.discover(lambda: self.expect(binds, body, env))
                if slot.shape is None:
                    self.uninit[slot.id] = slot
                    return inner({b.names[0]: Uninit(slot)})
                shape = slot.shape
            if self.discovery:
                centre = dist.mu if isinstance(dist, Normal) else 0.5 * (jnp.asarray(dist.lo) + dist.hi)
                return inner({b.names[0]: jnp.broadcast_to(jnp.asarray(centre, dtype=jnp.float64), shape)})
            key = self.noise_key(f"{b.names[0]}|{src(body)}")
            S = int(self.samples)
            if isinstance(dist, Normal):
                eps = jax.random.normal(key, (S,) + tuple(shape))
                draws = jnp.asarray(dist.mu) + jnp.asarray(dist.sigma) * eps     # reparameterised
            else:
                u = jax.random.uniform(key, (S,) + tuple(shape))
                draws = jnp.asarray(dist.lo) + (jnp.asarray(dist.hi) - dist.lo) * u

            def per_draw(k, z):
                with self.mode(noise_ctx=self.noise_ctx + (k,)):
                    return jnp.asarray(self.value(inner({b.names[0]: z})))

            return jnp.mean(jax.vmap(per_draw)(jnp.arange(S), draws), axis=0)

        raise SelError(f"cannot draw from {dist!r}")

    def integrate(self, node, env):
        if not node.binds or not all(isinstance(b, N.BindIn) for b in node.binds):
            raise SelError(f"write integrals as int[t: a..b] f or int[x: a..b, y: c..d] f: {src(node)}")
        doms = []
        for b in node.binds:
            dom = self.eval(b.domain, env)
            if not isinstance(dom, Range):
                raise SelError(f"the domain of '{b.name}' must be a range a..b")
            doms.append((b.name, float(np.asarray(dom.lo)), float(np.asarray(dom.hi))))
        if self.discovery:
            mid = {n: 0.5 * (lo + hi) for n, lo, hi in doms}
            return self.value(self.eval(node.body, env.child(mid)))
        if len(doms) == 1:
            name, lo, hi = doms[0]
            x, w = np.polynomial.legendre.leggauss(int((self.quad or 64) * self.quad_scale))
            t = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
            w = 0.5 * (hi - lo) * w
            vals = jax.vmap(lambda ti: jnp.asarray(self.value(self.eval(node.body, env.child({name: ti})))))(
                jnp.asarray(t))
            return jnp.tensordot(jnp.asarray(w), vals, axes=(0, 0))
        # several variables: a tensor-product Gauss-Legendre grid, 32 points per axis
        x, w = np.polynomial.legendre.leggauss(int((self.quad or 32) * self.quad_scale))
        ts = [0.5 * (hi - lo) * x + 0.5 * (hi + lo) for _, lo, hi in doms]
        ws = [0.5 * (hi - lo) * w for _, lo, hi in doms]
        names = [n for n, _, _ in doms]

        G = self.grid_integral(node, env, names, ts)
        if G is not None:
            W = ws[0]
            for wv in ws[1:]:
                W = np.multiply.outer(W, wv)
            return jnp.sum(jnp.asarray(W) * G)

        P = np.stack([g.ravel() for g in np.meshgrid(*ts, indexing="ij")], axis=1)
        W = np.prod(np.stack([g.ravel() for g in np.meshgrid(*ws, indexing="ij")], axis=1), axis=1)

        def f(p):
            bound = {n: p[k] for k, n in enumerate(names)}
            return jnp.asarray(self.value(self.eval(node.body, env.child(bound))))

        vals = jax.vmap(f)(jnp.asarray(P))
        return jnp.tensordot(jnp.asarray(W), vals, axes=(0, 0))

    def _binding_fingerprint(self, body, env, skip, _seen=None) -> tuple:
        """What the integrand's free names are bound to, so a verdict cached
        for one binding never approves another (SEL-1). Tensors and numbers
        count by shape only -- separability is structural, and their values
        change every solver iterate. A program-defined helper (a Closure) is
        rebuilt on every evaluation of a where-block, so it counts by its
        syntax node and, recursively, by what *it* captures -- keying on the
        object's id would miss the cache on every solver iterate and push
        every integral down the slow entangled path (the 15x report3 blowup).
        Anything else counts by identity, pinned so its id stays valid."""
        skip = set(skip)
        seen = _seen if _seen is not None else set()
        parts = []
        for nm in sorted({n.id for n in walk(body) if isinstance(n, N.Name)}):
            if nm in skip:
                continue
            e = env
            while e is not None and nm not in e.vars:
                e = e.parent
            if e is None:
                continue
            v = e.vars[nm]
            if isinstance(v, Thunk):
                v = self.force_thunk(e, nm, v)
            if isinstance(v, (int, float, complex, np.ndarray, jnp.ndarray)) or jnp.isscalar(v):
                parts.append((nm, "shape", tuple(jnp.shape(v))))
            elif isinstance(v, Closure):
                if id(v.body) in seen:                     # recursive helper
                    parts.append((nm, "closure", id(v.body), "rec"))
                else:
                    parts.append((nm, "closure", id(v.body),
                                  self._binding_fingerprint(v.body, v.env, v.params,
                                                            seen | {id(v.body)})))
            else:
                self._grid_pins = getattr(self, "_grid_pins", [])
                self._grid_pins.append(v)
                parts.append((nm, "id", id(v)))
        return tuple(parts)

    def grid_integral(self, node, env, names: list, ts: list):
        """Separable evaluation of an N-D integrand on the tensor quadrature
        grid: each variable binds to a broadcast axis array, so a Chebyshev
        unknown evaluates by matrix contraction instead of per-point Clenshaw
        (about n^2 less work, and no per-point reverse-mode residuals).

        Only valid when the integrand is pointwise in the coordinates -- a
        norm or dot product would entangle grid axes -- so the first concrete
        evaluation is verified against point evaluation at sampled nodes and
        the verdict is cached per integral; anything else falls back."""
        key = (src(node), self._binding_fingerprint(node.body, env, names))
        ok = self.grid_ok.get(key)
        if ok is False:
            return None
        try:
            G = self._grid_eval(node, env, names, ts)
            if G is None:
                return None
        except Exception:
            self.grid_ok[key] = False
            return None
        if ok is None:
            if isinstance(G, jax.core.Tracer):
                return None             # cannot verify inside a trace: stay on the safe path
            ok = self._grid_agrees(node, env, names, ts)
            self.grid_ok[key] = ok
        return G if ok else None

    def _grid_eval(self, node, env, names: list, ts: list):
        """The integrand on broadcast grid axes, or None when it poisons."""
        d = len(names)
        bound, ids = {}, set()
        for k, (nm, t) in enumerate(zip(names, ts)):
            arr = jnp.asarray(t, dtype=jnp.float64).reshape(
                [len(t) if j == k else 1 for j in range(d)])
            bound[nm] = arr
            ids.add(id(arr))
        with self.mode(grid_axes=self.grid_axes | ids):
            v = self.value(self.eval(node.body, env.child(bound)))
        if poison(v):
            return None
        return jnp.broadcast_to(jnp.asarray(v, dtype=jnp.float64),
                                tuple(len(t) for t in ts))

    def _randomized_env(self, body, env, skip, rng, _seen=None):
        """env overlaid with generic non-zero values for every float binding
        the integrand's free names reach, closures rebuilt recursively: the
        separability verdict is keyed by structure, so it must be judged at
        generic values -- a coefficient of zero hides a term that is not
        separable (SEL-20). Integers stay as they are: they are sizes and
        indices, not coefficients."""
        seen = _seen if _seen is not None else set()
        repl = {}
        for nm in sorted({n.id for n in walk(body) if isinstance(n, N.Name)}):
            if nm in set(skip):
                continue
            e = env
            while e is not None and nm not in e.vars:
                e = e.parent
            if e is None:
                continue
            v = e.vars[nm]
            if isinstance(v, Thunk):
                v = self.force_thunk(e, nm, v)
            if isinstance(v, (float, np.floating)):
                repl[nm] = float(rng.uniform(0.5, 1.5))
            elif isinstance(v, (np.ndarray, jnp.ndarray)) and jnp.issubdtype(jnp.asarray(v).dtype, jnp.floating):
                repl[nm] = jnp.asarray(rng.uniform(0.5, 1.5, jnp.shape(v)),
                                       dtype=jnp.asarray(v).dtype)
            elif isinstance(v, Closure) and id(v.body) not in seen:
                env2 = self._randomized_env(v.body, v.env, v.params, rng, seen | {id(v.body)})
                if env2 is not v.env:
                    repl[nm] = Closure(v.params, v.body, env2, v.name, v.index)
        return env.child(repl) if repl else env

    def _grid_agrees(self, node, env, names: list, ts: list) -> bool:
        """Does the grid evaluation match point evaluation at sampled nodes?
        Judged at generic values of every float the integrand reaches, so the
        verdict holds for the structure, not one lucky binding (SEL-20)."""
        rng = np.random.default_rng(0)
        renv = self._randomized_env(node.body, env, names, rng)
        try:
            G = self._grid_eval(node, renv, names, ts)
        except Exception:
            return False
        if G is None or isinstance(G, jax.core.Tracer):
            return False
        g = [len(t) for t in ts]
        picks = [tuple(int(rng.integers(0, gk)) for gk in g) for _ in range(4)]
        picks += [tuple(0 for _ in g), tuple(gk - 1 for gk in g)]
        for ix in picks:
            bound = {nm: jnp.asarray(ts[k][ix[k]], dtype=jnp.float64)
                     for k, nm in enumerate(names)}
            try:
                pv = self.value(self.eval(node.body, renv.child(bound)))
            except SelError:
                return False
            if poison(pv) or jnp.ndim(pv) != 0:
                return False
            a, b = float(np.asarray(pv)), float(np.asarray(G[ix]))
            if not (np.isfinite(a) and abs(a - b) <= 1e-9 * (1.0 + abs(a))):
                return False
        return True

    def gradient(self, node, env):
        names = self.index_vars(node)
        if len(names) != 1:
            raise SelError(f"take gradients with respect to one variable at a time: {src(node)}")
        name = names[0]
        raw = self.eval(N.Name(name), env)
        x0 = self.value(raw)
        if poison(x0):
            return UNKNOWN
        if self.discovery:
            # the gradient's shape is already known (it is x0's), but the body
            # must still be evaluated: module parameters read only under '[y]
            # would otherwise never be touched, and a bare @ selection would
            # miss them ("nothing to choose")
            try:
                self.value(self.eval(node.body, env.child({name: jnp.asarray(x0, dtype=jnp.float64)})))
            except SelError:
                pass
            return jnp.zeros_like(jnp.asarray(x0, dtype=jnp.float64))
        x0 = jnp.asarray(x0, dtype=jnp.float64)

        if id(raw) in self.grid_axes:
            # an integration axis in grid mode: '[x] is the pointwise partial
            # derivative, which forward mode gives in one pass (tangent = 1)
            def f(v):
                with self.mode(grid_axes=self.grid_axes | {id(v)}):
                    out = self.value(self.eval(node.body, env.child({name: v})))
                return jnp.asarray(out, dtype=jnp.float64)

            return jax.jvp(f, (x0,), (jnp.ones_like(x0),))[1]

        def f(v):
            out = self.value(self.eval(node.body, env.child({name: v})))
            return jnp.asarray(out, dtype=jnp.float64)

        return jax.grad(f)(x0)
