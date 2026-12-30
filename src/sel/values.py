"""Runtime values.

Tensors are plain JAX arrays (or Python numbers). Everything else that a
program can produce is one of the classes below.
"""
from __future__ import annotations

import itertools
import math
import os
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np

def _f32_requested() -> bool:
    """SEL_F32: 1 or true for single precision; unset, 0 or false for double."""
    v = os.environ.get("SEL_F32", "")
    if v.strip().lower() in ("", "0", "false"):
        return False
    if v.strip().lower() in ("1", "true"):
        return True
    raise ValueError(f"SEL_F32 must be 1 or true (single precision), or 0 or false, got {v!r}")


X64 = not _f32_requested()


def _quiet_f32():
    # sel asks for float64 by name everywhere; under float32 JAX narrows each
    # request and would warn about every one
    import warnings
    warnings.filterwarnings("ignore", message="Explicitly requested dtype")


if X64:
    jax.config.update("jax_enable_x64", True)
else:
    # single precision: 2-30x faster on GPUs, results match f64 to ~1e-6
    _quiet_f32()


def precision_scope(x64: bool | None):
    """Work in float64 (True) or float32 (False) inside a `with`, leaving the
    rest of the process alone. None: whatever the process already uses."""
    import contextlib
    if x64 is None:
        return contextlib.nullcontext()
    if not x64:
        _quiet_f32()
    enable = getattr(jax, "enable_x64", None)
    if enable is None:
        from jax.experimental import enable_x64 as enable
    return enable(x64)


@dataclass(frozen=True)
class Precision:
    """The tolerances by which solvers judge their results, calibrated to the
    working precision. The call sites all name their tolerance through
    PRECISION rather than a literal, and PRECISION answers for the precision
    in force where it is read."""
    name: str
    grad_tol: float     # stationarity: ||g|| <= grad_tol (1 + |f|) (deterministic)
    loose_tol: float    # the forgiving variant stochastic witnesses are judged by
    deep_tol: float     # the extra-strict "safely stationary" check
    floor: float        # grad_converged's absolute floor ...
    cap: float          # ... and its cap for runaway objectives
    viol_tol: float     # constraints count as met below this violation
    al_stop: float      # the augmented Lagrangian stops escalating below this
    gtol: float         # handed to scipy's L-BFGS-B
    ftol: float
    curvature: bool     # is the two-scale curvature probe meaningful here?


FLOAT64 = Precision("float64", 1e-6, 1e-4, 1e-9, 1e-9, 1e-3, 1e-6, 1e-9, 1e-10, 1e-15, True)
FLOAT32 = Precision("float32", 1e-4, 1e-3, 1e-6, 1e-7, 1e-2, 1e-4, 1e-6, 1e-5, 3e-8, False)


class _Working:
    """The Precision in force here and now: the process's own, or the one a
    program's `dtype` setting put in scope (see precision_scope)."""

    def __getattr__(self, field):
        return getattr(FLOAT64 if jax.config.jax_enable_x64 else FLOAT32, field)


PRECISION = _Working()


class SelError(Exception):
    """A runtime error in a Selection Calculus program."""


class SubscriptError(SelError):
    """A subscript outside its axis: never swallowed where other errors in a
    look around an answer are."""


# ---------------------------------------------------------------- discovery markers

class _Unknown:
    """Poison value used while discovering shapes: anything touching it is unknown."""

    def __repr__(self) -> str:
        return "<unknown>"


UNKNOWN = _Unknown()


class Uninit:
    """A decision variable whose shape has not been inferred yet."""

    def __init__(self, slot: "Slot"):
        self.slot = slot


class Probe:
    """Stand-in for a bound index while its range is being discovered.

    Indexing a tensor of length n with `i + k` requires 0 <= i + k < n, so the
    probe narrows its range to [lo, hi): `x[t+1]` lowers hi, `s[t-1]` raises lo.
    """

    def __init__(self, name: str):
        self.name = name
        self.lo = 0
        self.hi: int | None = None
        self.plain: set = set()           # lengths seen through a plain x[i]
        self.offsets = False              # was i ever shifted (x[i+1], s[i-1])?

    def record(self, size: int, offset: int):
        if offset == 0:
            self.plain.add(size)
        else:
            self.offsets = True
        self.lo = max(self.lo, -offset)
        hi = size - offset
        self.hi = hi if self.hi is None else min(self.hi, hi)

    def check(self, where: str):
        """Unequal lengths are a mistake unless shifts show the ranges are meant to overlap."""
        if len(self.plain) > 1 and not self.offsets:
            a, b = sorted(self.plain)[:2]
            raise SelError(f"index '{self.name}' ranges over {a} in one place and {b} in another "
                           f"in {where}")

    @property
    def size(self):
        return self.hi


class ProbeOffset:
    """A probe plus a constant: the t+1 in x[t+1]."""

    def __init__(self, probe: Probe, k: int):
        self.probe, self.k = probe, k


# ---------------------------------------------------------------- decision variables

class Slot:
    """Storage for one decision variable or module parameter."""

    _ids = itertools.count()

    def __init__(self, name: str, shape=None, init: str = "zeros", owner: str | None = None):
        self.id = next(Slot._ids)
        self.name = name
        self.shape = None if shape is None else tuple(int(s) for s in shape)
        self.init = init          # zeros | glorot | normal
        self.owner = owner        # module name for module parameters
        self.fallback = None      # shape to use if nothing else determines one

    def initial(self, key, randomize: bool = False):
        shape = self.shape
        mode = "normal" if (randomize and self.init == "zeros") else self.init
        if mode == "zeros":
            return jnp.zeros(shape)
        if mode == "glorot":
            if len(shape) >= 2:
                return jax.random.normal(key, shape) / math.sqrt(shape[-1])
            return jnp.zeros(shape)
        return jax.random.normal(key, shape)

    def __repr__(self) -> str:
        return f"Slot({self.name}, shape={self.shape})"


class SlotRef:
    """Environment entry for a decision variable; reading it gives its current value."""

    def __init__(self, slot: Slot):
        self.slot = slot


class _SlotValues(dict):
    """Slot values plus a version stamp: every write invalidates thunk caches."""

    def __init__(self):
        super().__init__()
        self.version = 0

    def __setitem__(self, k, v):
        self.version += 1
        super().__setitem__(k, v)


class Store:
    """Current values of every slot: the session's parameter memory."""

    def __init__(self, seed: int = 0):
        self.values: _SlotValues = _SlotValues()
        self.seed = seed
        self.key = jax.random.PRNGKey(seed)
        self.pending = None      # while discovery is abstract: {slot: its key}

    def next_key(self):
        with jax.ensure_compile_time_eval():
            self.key, k = jax.random.split(self.key)
        return k

    def get(self, slot: Slot):
        return self.values.get(slot.id)

    def defer(self, slot: Slot):
        """Draw a slot's key now, in the order init would, and its value later."""
        if self.get(slot) is None and slot not in self.pending:
            self.pending[slot] = self.next_key()

    def fill(self, pending: dict):
        """Give deferred slots the values init would have given them, bit for
        bit, from one compiled function rather than several per shape."""
        drawn = []
        for slot, key in pending.items():
            if slot.init == "normal" or (slot.init == "glorot" and len(slot.shape) >= 2):
                drawn.append((slot, key))
            else:
                self.values[slot.id] = jnp.asarray(np.zeros(slot.shape))
        if len(drawn) < 2:
            for slot, key in drawn:
                self.init(slot, key)
            return
        shapes = [slot.shape for slot, _ in drawn]
        draws = jax.jit(lambda ks: [jax.random.normal(k, s) for k, s in zip(ks, shapes)])(
            [key for _, key in drawn])
        for (slot, _), v in zip(drawn, draws):
            # the scale is applied outside, as Slot.initial does: the compiler
            # may divide differently inside, and starts must not move
            self.values[slot.id] = v / math.sqrt(slot.shape[-1]) if slot.init == "glorot" else v

    def init(self, slot: Slot, key=None, randomize: bool = False):
        # Initial values never depend on traced inputs; keep them concrete even
        # when a variable is first met inside a function JAX is compiling.
        with jax.ensure_compile_time_eval():
            v = slot.initial(key if key is not None else self.next_key(), randomize)
        self.values[slot.id] = v
        return v


# ---------------------------------------------------------------- environments

class Thunk:
    """A lazily evaluated definition."""

    def __init__(self, compute, name: str, node=None):
        self.compute = compute
        self.name = name
        self.node = node         # the Def (or tuple of Defs) this computes, for syntax scans
        self.running = False
        self.cached = None       # (store version, value) when the value read slots


class Env:
    def __init__(self, vars: dict | None = None, parent: "Env | None" = None):
        self.vars = dict(vars or {})
        self.parent = parent

    def child(self, vars: dict | None = None) -> "Env":
        return Env(vars, self)

    def has(self, name: str) -> bool:
        e = self
        while e is not None:
            if name in e.vars:
                return True
            e = e.parent
        return False


# ---------------------------------------------------------------- functions

class Fn:
    """Anything that can be applied."""

    name = "function"

    def call(self, ev, args: tuple):
        raise NotImplementedError

    def slots(self, ev) -> list:
        return []


class Builtin(Fn):
    def __init__(self, name: str, fn, raw: bool = False):
        self.name, self.fn, self.raw = name, fn, raw

    def call(self, ev, args):
        if not self.raw:
            args = tuple(ev.value(a) for a in args)
            if any(a is UNKNOWN or isinstance(a, Uninit) for a in args):
                return UNKNOWN
        return self.fn(*args)

    def __repr__(self) -> str:
        return f"<builtin {self.name}>"


class Closure(Fn):
    def __init__(self, params: tuple, body, env: Env, name: str = "lambda", index=None,
                 origin=None):
        self.params, self.body, self.env, self.name = params, body, env, name
        self.index = index        # for f(x)[i] = ...: the index names
        self.origin = origin      # the Def this closure came from, for strategy identity
        self._slots_busy = False

    def call(self, ev, args):
        if len(args) > len(self.params):
            raise SelError(f"'{self.name}' takes {len(self.params)} argument(s), got {len(args)}")
        bound = dict(zip(self.params, args))
        if len(args) < len(self.params):
            rest = self.params[len(args):]
            return Closure(rest, self.body, self.env.child(bound), self.name, self.index,
                           self.origin)
        env = self.env.child(bound)
        if self.index is not None:
            return ev.pointwise(self.index, self.body, env, self.name)
        v = ev.eval(self.body, env)
        return ev.label(v, self.name, origin=self.origin)

    def slots(self, ev):
        if self._slots_busy:
            return []
        self._slots_busy = True
        try:
            return ev.slots_in_env(self.body, self.env, exclude=set(self.params))
        finally:
            self._slots_busy = False

    def __repr__(self) -> str:
        return f"<function {self.name}({', '.join(self.params)})>"


class Compose(Fn):
    """f >> g >> h"""

    def __init__(self, parts: list):
        self.parts = parts
        self.name = " >> ".join(getattr(p, "name", "?") for p in parts)

    def call(self, ev, args):
        x = args if len(args) != 1 else args[0]
        for k, p in enumerate(self.parts):
            x = ev.apply(p, x)
        return x

    def slots(self, ev):
        out = []
        for p in self.parts:
            out += p.slots(ev) if isinstance(p, Fn) else []
        return _unique(out)

    def __repr__(self) -> str:
        return f"<pipeline {self.name}>"


class FanOut(Fn):
    def __init__(self, f, g):
        self.f, self.g = f, g
        self.name = "fanout"

    def call(self, ev, args):
        x = args if len(args) != 1 else args[0]
        return (ev.apply(self.f, x), ev.apply(self.g, x))

    def slots(self, ev):
        return _unique(self.f.slots(ev) + self.g.slots(ev))


class MappedFn(Fn):
    """map(f): apply a single-vector function to every row (the leading axis).

    Lets single-vector modules work on sequences without index boilerplate:
    out(dm, v) ? Wo[v, dm] = map(\\x. Wo norm(x))."""

    def __init__(self, f):
        if not isinstance(f, Fn):
            raise SelError("map(f) takes a function, e.g. map(lin(n, m))")
        self.f = f
        self.name = f"map({getattr(f, 'name', 'f')})"

    def call(self, ev, args):
        if len(args) != 1:
            raise SelError(f"{self.name} takes one tensor")
        x = ev.value(args[0])
        if x is UNKNOWN or isinstance(x, Uninit):
            return UNKNOWN
        x = jnp.asarray(x)
        if x.ndim == 0:
            raise SelError(f"{self.name} maps over a leading axis; got a scalar")
        one = lambda row: ev.value(self.f.call(ev, (row,)))
        rep = one(x[0])                        # discovery: shapes first, vmap after
        if rep is UNKNOWN or isinstance(rep, Uninit):
            return UNKNOWN
        return jax.vmap(lambda r: jnp.asarray(one(r)))(x)

    def slots(self, ev):
        return self.f.slots(ev)

    def __repr__(self) -> str:
        return f"<{self.name}>"


class ParFn(Fn):
    """par(n, f): n fresh copies of f applied to the same input, outputs
    concatenated on the last axis -- multi-head attention in one line."""

    def __init__(self, parts: list):
        self.parts = parts
        self.name = f"par({len(parts)}, {getattr(parts[0], 'name', 'f')})"

    def call(self, ev, args):
        x = args if len(args) != 1 else args[0]
        outs = [ev.value(ev.apply(p, x)) for p in self.parts]
        if any(o is UNKNOWN or isinstance(o, Uninit) for o in outs):
            return UNKNOWN
        return jnp.concatenate([jnp.atleast_1d(jnp.asarray(o)) for o in outs], axis=-1)

    def slots(self, ev):
        out = []
        for p in self.parts:
            out += p.slots(ev)
        return _unique(out)

    def __repr__(self) -> str:
        return f"<{self.name}>"


class ModuleCtor(Fn):
    """lin(n, m) ? W[m, n], b[m] = \\x. W x + b"""

    def __init__(self, stmt, env: Env):
        self.stmt, self.env = stmt, env
        self.name = stmt.name
        self.count = itertools.count()

    def call(self, ev, args):
        return ev.instantiate(self, args)

    def __repr__(self) -> str:
        return f"<module constructor {self.name}>"


class ModuleInstance(Fn):
    def __init__(self, name: str, own: list, inner: Fn):
        self.name, self.own, self.inner = name, own, inner

    def call(self, ev, args):
        return self.inner.call(ev, args)

    def slots(self, ev):
        return _unique(self.own + self.inner.slots(ev))

    def __repr__(self) -> str:
        shapes = ", ".join(f"{s.name}{list(s.shape)}" for s in self.own)
        return f"<module {self.name}: {shapes}>"


class ChebFn(Fn):
    """A function variable u: R -> R discretised as a Chebyshev series on [a, b]."""

    def __init__(self, name: str, slot: Slot, a: float, b: float):
        self.name, self.slot, self.a, self.b = name, slot, float(a), float(b)

    def call(self, ev, args):
        (t,) = args
        c = ev.read(self.slot)
        if isinstance(c, Uninit):
            return UNKNOWN
        t = jnp.asarray(ev.value(t), dtype=jnp.float64)
        x = (2.0 * t - self.a - self.b) / (self.b - self.a)
        return clenshaw(c, x)

    def slots(self, ev):
        return [self.slot]

    def __repr__(self) -> str:
        return f"<function variable {self.name}: Chebyshev degree {self.slot.shape[0] - 1} on [{self.a:g}, {self.b:g}]>"


def clenshaw(c, x):
    """Sum of c[k] T_k(x) over c's leading axis by Clenshaw's recurrence, as one
    scan (small graph, cheap derivatives). c may have trailing axes (a tensor-
    product series contracted one axis at a time); they broadcast against x."""
    c = jnp.asarray(c)
    shape = jnp.broadcast_shapes(c.shape[1:], jnp.shape(x))
    if c.shape[0] == 1:
        return c[0] * jnp.ones(shape, dtype=c.dtype)

    def step(carry, ck):
        b1, b2 = carry
        return (ck + 2.0 * x * b1 - b2, b1), None

    zero = jnp.zeros(shape, dtype=c.dtype)
    (b1, b2), _ = jax.lax.scan(step, (zero, zero), c[:0:-1])
    return c[0] + x * b1 - b2


class ChebNFn(Fn):
    """A function variable u: (R, ..., R) -> R as a tensor-product Chebyshev
    series on a box, contracted one axis at a time with Clenshaw. A vector-
    valued unknown u: (R, ..., R) -> R[k] is one series per component (the
    slot's leading axis)."""

    def __init__(self, name: str, slot: Slot, domains: list, out: int | None = None):
        self.name, self.slot, self.out = name, slot, out
        self.domains = [(float(a), float(b)) for a, b in domains]

    def at(self, C, ts):
        """Evaluate at one point (scalars), contracting the leading axis per variable."""
        if self.out is not None:
            return jax.vmap(lambda c: self.at1(c, ts))(C)
        return self.at1(C, ts)

    def at1(self, C, ts):
        v = C
        for (a, b), t in zip(self.domains, ts):
            v = clenshaw(v, (2.0 * t - a - b) / (b - a))
        return v

    def call(self, ev, args):
        if len(args) == 1 and isinstance(args[0], tuple):
            args = args[0]
        d = len(self.domains)
        if len(args) != d:
            raise SelError(f"'{self.name}' is a function of {d} variables: "
                           f"{self.name}({', '.join('xyzw'[:d] or 'x')})")
        C = ev.read(self.slot)
        if isinstance(C, Uninit):
            return UNKNOWN
        ts = [jnp.asarray(ev.value(a), dtype=jnp.float64) for a in args]
        if all(t.shape == () for t in ts):
            return self.at(C, ts)
        shape = jnp.broadcast_shapes(*(t.shape for t in ts))     # elementwise over grids
        if self.out is None:
            sep = self.at_separable(C, self.as_axes(ts, shape) or ts, shape)
            if sep is not None:
                return sep
        # scattered points: evaluate in blocks, so the Clenshaw recurrence
        # carries block x n^(d-1) intermediates instead of points x n^(d-1)
        flat = jnp.stack([jnp.broadcast_to(t, shape).ravel() for t in ts], axis=1)
        v = jax.lax.map(lambda p: self.at(C, tuple(p[k] for k in range(len(ts)))),
                        flat, batch_size=4096)
        return v.reshape(shape + v.shape[1:])

    @staticmethod
    def as_axes(ts, shape):
        """Concrete meshgrid arguments (each constant along all axes but one)
        reduced to broadcast axes, so np.meshgrid output takes the separable
        path too. None when any argument is traced or genuinely scattered."""
        nd = len(shape)
        out = []
        for t in ts:
            if t.ndim == 0 or sum(s != 1 for s in t.shape) <= 1:
                out.append(t)                        # scalar or already an axis
                continue
            if isinstance(t, jax.core.Tracer) or t.shape != tuple(shape):
                return None
            a = np.asarray(t)
            axis = None
            for k in range(nd):
                others = tuple(j for j in range(nd) if j != k)
                if a.shape[k] > 1 and float(np.max(np.ptp(a, axis=others))) == 0.0:
                    axis = k
                    break
            if axis is None:
                return None
            idx = tuple(slice(None) if j == axis else slice(0, 1) for j in range(nd))
            out.append(jnp.asarray(a[idx]))
        return out

    def at_separable(self, C, ts, shape):
        """When each argument varies along its own broadcast axis (a tensor
        quadrature grid), evaluate by contracting one Chebyshev design matrix
        per axis -- about n^2 less work than per-point Clenshaw. Returns None
        when the arguments are not separable."""
        nd = len(shape)
        axes = []
        for t in ts:
            nz = [i for i, s in enumerate(t.shape) if s != 1]
            if len(nz) > 1:
                return None
            axes.append(nz[0] + (nd - t.ndim) if nz else None)   # align trailing
        varying = [a for a in axes if a is not None]
        if len(set(varying)) != len(varying):
            return None                                          # two variables share an axis
        v = C
        for k in reversed(range(len(ts))):
            a, b = self.domains[k]
            u = (2.0 * ts[k].reshape(-1) - a - b) / (b - a)
            n = v.shape[k]
            cols = [jnp.ones_like(u)]
            if n > 1:
                cols.append(u)
            for _ in range(n - 2):
                cols.append(2.0 * u * cols[-1] - cols[-2])
            T = jnp.stack(cols[:n], axis=-1)                     # (points_k, n_k)
            v = jnp.tensordot(v, T, axes=(k, 1))                 # point axes append at the back
        # v's trailing point axes are in reverse variable order; place each at
        # its broadcast axis
        order = sorted(range(len(ts)), key=lambda k: -1 if axes[k] is None else axes[k])
        v = jnp.transpose(v, [len(ts) - 1 - k for k in order])
        out = [1] * nd
        for k in range(len(ts)):
            if axes[k] is not None:
                out[axes[k]] = ts[k].size
        return jnp.broadcast_to(v.reshape(out), shape)

    def slots(self, ev):
        return [self.slot]

    def __repr__(self) -> str:
        box = " x ".join(f"[{a:g}, {b:g}]" for a, b in self.domains)
        size = "x".join(str(n) for n in self.slot.shape)
        vec = f" -> R[{self.out}]" if self.out else ""
        return f"<function variable {self.name}: Chebyshev {size} on {box}{vec}>"


class ChebConst(Fn):
    """A Chebyshev series with fixed (possibly traced) coefficients."""

    def __init__(self, name, coef, a, b):
        self.name, self.coef, self.a, self.b = name, coef, a, b

    def call(self, ev, args):
        (t,) = args
        t = jnp.asarray(ev.value(t), dtype=jnp.float64)
        return clenshaw(self.coef, (2.0 * t - self.a - self.b) / (self.b - self.a))


class Scaled(Fn):
    """A tensor juxtaposed with a function scales it pointwise: (p log) p = p * log p."""

    def __init__(self, scale, fn: Fn):
        self.scale, self.fn = scale, fn
        self.name = "scaled " + getattr(fn, "name", "function")

    def call(self, ev, args):
        return ev.arith("*", self.scale, ev.value(self.fn.call(ev, args)))

    def slots(self, ev):
        return self.fn.slots(ev)

    def __repr__(self) -> str:
        return f"<{self.name}>"


class RecView:
    """The value of s inside its own recurrence s[t] = f(s[t-1], ...): the last K values."""

    def __init__(self, name: str, carry, K: int):
        self.name, self.carry, self.K = name, carry, K


class DerivFn(Fn):
    def __init__(self, f: Fn):
        self.f = f
        self.name = getattr(f, "name", "f") + "'"

    def call(self, ev, args):
        (t,) = args
        t = jnp.asarray(ev.value(t), dtype=jnp.float64)
        scalar = lambda s: jnp.asarray(ev.value(self.f.call(ev, (s,))), dtype=jnp.float64)
        if t.shape == ():
            return jax.grad(scalar)(t)
        return jax.vmap(jax.grad(scalar))(t)

    def slots(self, ev):
        return self.f.slots(ev)


# ---------------------------------------------------------------- distributions

class DataSet:
    """A finite data set; drawing from it means averaging over its rows."""

    def __init__(self, *arrays):
        self.arrays = tuple(jnp.asarray(a) for a in arrays)
        n = {a.shape[0] for a in self.arrays}
        if len(n) != 1:
            raise SelError(f"data columns have different lengths: {sorted(n)}")
        self.n = n.pop()

    def take(self, idx):
        """The rows at idx, one array per column."""
        return tuple(a[idx] for a in self.arrays)

    def first(self):
        return tuple(a[0] for a in self.arrays)

    def __repr__(self) -> str:
        cols = ", ".join(str(tuple(a.shape[1:])) for a in self.arrays)
        return f"<data: {self.n} rows of {cols}>"


class Distribution:
    """Base class: something you can draw from (x ~ D) and evaluate densities of."""


class Discrete(Distribution):
    """A distribution over finitely many values (soft selection, integer uniform)."""

    def __init__(self, probs, support=None):
        self.probs = probs
        self.support = support          # None means 0..n-1

    def value_at(self, j):
        return j if self.support is None else self.support[j]

    def logpdf(self, k):
        k = jnp.asarray(k)
        if self.support is not None:
            k = k - self.support[0]
        return jnp.log(self.probs[k.astype(jnp.int32)])

    def __repr__(self) -> str:
        return f"<distribution over {jnp.shape(self.probs)[0]} outcomes>"


class Normal(Distribution):
    """N(mu, sigma), elementwise independent. Shape None means: infer it from use."""

    def __init__(self, mu=0.0, sigma=1.0, shape=None):
        self.mu, self.sigma = mu, sigma
        self.shape = shape

    def logpdf(self, x):
        x, mu, s = jnp.asarray(x), jnp.asarray(self.mu), jnp.asarray(self.sigma)
        z = (x - mu) / s
        return jnp.sum(-0.5 * z * z - jnp.log(s) - 0.5 * jnp.log(2 * jnp.pi) * jnp.ones_like(z))

    def __repr__(self) -> str:
        return "<standard normal>" if self.shape is None else "<normal distribution>"


class Uniform(Distribution):
    """Continuous U(a, b), elementwise."""

    def __init__(self, lo, hi):
        self.lo, self.hi = lo, hi
        self.shape = jnp.broadcast_shapes(jnp.shape(lo), jnp.shape(hi))

    def logpdf(self, x):
        x = jnp.asarray(x)
        inside = (x >= self.lo) & (x <= self.hi)
        return jnp.sum(jnp.where(inside, -jnp.log(jnp.asarray(self.hi) - self.lo), -jnp.inf))

    def __repr__(self) -> str:
        return "<uniform distribution>"


class NormalFamily(Fn):
    """`N` on its own is the standard normal; `N(mu, s)` builds one."""

    name = "N"

    def call(self, ev, args):
        args = tuple(ev.value(a) for a in args)
        if any(a is UNKNOWN or isinstance(a, Uninit) for a in args):
            return UNKNOWN
        mu = args[0] if args else 0.0
        s = args[1] if len(args) > 1 else 1.0
        return Normal(mu, s, jnp.broadcast_shapes(jnp.shape(mu), jnp.shape(s)))

    def __repr__(self) -> str:
        return "<standard normal N>"


class UniformFamily(Fn):
    """U(a, b): integers give a discrete uniform over a..b, otherwise continuous."""

    name = "U"

    def call(self, ev, args):
        a, b = (ev.value(x) for x in args)
        if isinstance(a, int) and isinstance(b, int):
            n = b - a + 1
            return Discrete(jnp.ones(n) / n, jnp.arange(a, b + 1))
        return Uniform(a, b)


class LogDensity(Fn):
    """`log D` for a distribution D: applying it to x gives log p(x), computed stably."""

    def __init__(self, dist: Distribution):
        self.dist = dist
        self.name = "log density"

    def call(self, ev, args):
        (x,) = args
        x = ev.value(x)
        if x is UNKNOWN or isinstance(x, Uninit):
            return UNKNOWN
        return self.dist.logpdf(x)


@dataclass
class Range:
    lo: object
    hi: object


# ---------------------------------------------------------------- selections

class Selection:
    """A lazily solved selection: argmin / argmax / min / max over continuous variables."""

    def __init__(self, node, env: Env, label: str | None = None):
        self.node, self.env, self.label = node, env, label
        self.origin = None       # the Def this was the value of, if any: strategy
                                 # lines attach to the top-level definition, not
                                 # to every selection that shares its name
        self.witness = None

    def __repr__(self) -> str:
        return f"<selection {self.label or self.node.kind} (unsolved)>" if self.witness is None \
            else f"<selection {self.label or self.node.kind}: solved>"


@dataclass
class Witness:
    """The result of solving a selection, with the evidence for it."""

    label: str
    kind: str
    values: dict
    value: object
    objective: float
    violation: float
    method: str
    iterations: int
    converged: bool
    grad_norm: float | None = None
    starts: list = field(default_factory=list)
    note: str = ""
    inner: list = field(default_factory=list)      # witnesses of inner selections
    distinct: int | None = None                    # distinct multi-start solutions (argmin/argmax)
    scope: object = None                           # (evaluator, env): the solved selection's scope
    reason: str | None = None                      # why the solver stopped: "gradient" (first-order
                                                   # test passed), "stalled", "iteration limit",
                                                   # "constraints" (infeasible), "budget" (stochastic)
    curvature: str | None = None                   # second-order verdict at the solution: "strict",
                                                   # "flat", "saddle", "inconclusive" (None: not tested)
    via_origin: str | None = None                  # where the strategy came from when it was not the
                                                   # program's own via line: a sidecar config's name
    dtype: str = "float64"                         # the working precision this was solved at; under
                                                   # float32 the witness says so and its evidence
                                                   # is judged by float32 tolerances; under
                                                   # `certify: f64` it reads "solved in f32,
                                                   # certified in f64" (or "measured in f64",
                                                   # when the float64 pass does not certify)
    x64: bool = field(repr=False, default_factory=lambda: bool(jax.config.jax_enable_x64))
                                                   # the precision in force when it was made
    residuals: list = field(default_factory=list)  # equation evidence: one (rms, scale, satisfied,
                                                   # domain) per integral-of-squared-residuals term
                                                   # in the objective; [] when none qualify
    squares: Optional[tuple] = None                # when the objective is a sum of squares: (value,
                                                   # value at the start, solved), solved True, False
                                                   # or None for in between; None when it is not one
    caveats: list = field(default_factory=list)    # machine-readable reasons the NUMBER may be
                                                   # wrong even though the gradient test passed:
                                                   # "under-resolved quadrature", "unresolved
                                                   # basis for 'u'", "edge of the search grid", ...
                                                   # Each has a sentence in the note.
    point: object = field(default=None, repr=False)   # the solver's flat iterate, for a second
                                                   # measurement at exactly this point
    problem: object = field(default=None, repr=False)  # the objective and constraints, open for
                                                   # questions around the answer (SolvedProblem);
                                                   # None for min-max games
    spectrum: object = field(default=None, repr=False)  # via eigen: every eigenvalue of the
                                                   # discrete problem, the objective's first

    @property
    def certified(self):
        """The verdict the notes support: converged AND free of every
        caveat that says the number itself may be wrong (an unresolved
        basis, an under-resolved integral, a grid edge, a non-smooth
        objective under a gradient method, a zero start that never
        moved).  A research session's finding was that the notes
        outrank the boolean -- `converged` passed at wrong answers the
        notes flagged, so this derives the boolean from the notes.
        Stochastic solves (converged None: a budget, not a test) are
        never certified; judge them by their measured objective."""
        # bool() because nelder and grid return numpy booleans, and
        # np.True_ is not the object True (F88); None (a step budget,
        # not a convergence test) stays uncertified
        return self.converged is not None and bool(self.converged) and not self.caveats

    def __getitem__(self, name):
        return self.values[name]

    def _in_its_precision(self, compute):
        """compute() in the precision of the solve: the solved values are held
        in it, and a float32 program's numbers do not mix with float64 ones."""
        with precision_scope(self.x64):
            return compute()

    def fn(self, name: str, grid: bool = False):
        """A definition from the selection's `where` block (or scope), callable
        from Python with the solved values. With grid=True, array arguments
        broadcast and evaluate elementwise."""
        if self.scope is None:
            raise SelError(f"this witness keeps no scope to look '{name}' up in")
        ev, env = self.scope
        v = self._in_its_precision(lambda: ev.lookup(env, name))
        if not isinstance(v, Fn):
            return self._in_its_precision(lambda: ev.value(v))

        def measure(args):
            ts = tuple(jnp.asarray(a, dtype=jnp.float64) for a in args)
            if grid and any(t.ndim for t in ts):
                shape = jnp.broadcast_shapes(*(t.shape for t in ts))
                flat = [jnp.broadcast_to(t, shape).ravel() for t in ts]
                out = jax.vmap(lambda *p: jnp.asarray(ev.value(v.call(ev, p))))(*flat)
                return out.reshape(tuple(shape) + out.shape[1:])
            return ev.value(v.call(ev, ts))

        def call(*args):
            return self._in_its_precision(lambda: measure(args))

        call.__name__ = name
        return call

    def __repr__(self) -> str:
        lines = [f"{self.kind} {self.label}: objective {self.objective:.6g} via {self.method}"
                 + (f" (strategy from {self.via_origin})" if self.via_origin else "")
                 + ("" if self.dtype == "float64" else f" [{self.dtype}]")]
        if self.converged is None:          # stochastic: a fixed budget, no convergence claim
            detail = f"ran {self.iterations} steps"
        else:
            status = "converged" if self.converged else "NOT converged"
            detail = f"{status} in {self.iterations} iterations"
        if self.grad_norm is not None:
            detail += f", gradient norm {self.grad_norm:.2e}"
        if self.violation:
            detail += f", constraint violation {self.violation:.2e}"
        lines.append("  " + detail)
        if len(self.starts) > 1:
            finite = [s for s in self.starts if math.isfinite(s)]
            lo, hi = (min(finite), max(finite)) if finite else (min(self.starts), max(self.starts))
            line = f"  {len(self.starts)} starts: objectives {lo:.6g} .. {hi:.6g}"
            agree = bool(finite) and abs(hi - lo) <= 1e-6 * (1 + abs(lo))
            if len(finite) < len(self.starts):
                line += f" ({len(self.starts) - len(finite)} non-finite run(s) excluded) (DISAGREE)"
            elif agree and (self.distinct or 1) > 1:
                line += f" agree, but {self.distinct} distinct solutions (not unique)"
            elif agree:
                line += " (agree)"
            else:
                line += " (DISAGREE)"
            lines.append(line)
        for w in self.inner:
            status = ("ran" if w.converged is None
                      else "converged" if w.converged else "NOT converged")
            detail = f"  inner {w.kind} {w.label}: via {w.method}, {status} in {w.iterations} iterations"
            if w.grad_norm is not None:
                detail += f", gradient norm {w.grad_norm:.2e}"
            lines.append(detail)
        for k, v in self.values.items():
            lines.append(f"  {k} = {_short(v)}")
        if self.note:
            lines.append("  note: " + self.note)
        return "\n".join(lines)


def _short(v) -> str:
    try:
        a = jnp.asarray(v)
    except TypeError:
        return repr(v)
    if a.size > (8 if a.ndim < 2 else 36) or a.ndim > 2:
        return f"array{tuple(a.shape)}"
    fmt = lambda x: f"{x:.6g}"
    if a.ndim == 0:
        return fmt(float(a))
    rows = a.reshape(-1, a.shape[-1]) if a.ndim > 1 else a[None, :]
    body = ["[" + ", ".join(fmt(float(x)) for x in r) + "]" for r in rows]
    return body[0] if a.ndim == 1 else "[" + ", ".join(body) + "]"


def _unique(slots: list) -> list:
    seen, out = set(), []
    for s in slots:
        if s.id not in seen:
            seen.add(s.id)
            out.append(s)
    return out


class PathBuiltin(Fn):
    """A loader whose first argument is a file path, resolved against the program's folder."""

    def __init__(self, name: str, fn):
        self.name, self.fn = name, fn
        self.cache = {}

    def call(self, ev, args):
        from .data import resolve
        args = tuple(ev.value(a) for a in args)
        if not args or not isinstance(args[0], str):
            raise SelError(f'{self.name}(path, ...) needs a path in quotes, e.g. {self.name}("file")')
        path = resolve(ev, args[0])
        key = (path,) + tuple(a if isinstance(a, (str, int, float)) else id(a) for a in args[1:])
        if key not in self.cache:
            try:
                self.cache[key] = self.fn(path, *args[1:])
            except FileNotFoundError:
                raise SelError(f"{self.name}: no such file: {path}") from None
        return self.cache[key]

    def __repr__(self) -> str:
        return f"<loader {self.name}>"


class DrawFn(Fn):
    """draw(P, G): G samples from a discrete distribution P (e.g. a policy).

    The samples are fixed for a given context (data row, outer iteration),
    so an inner solver sees the same group every step, as in PPO/GRPO.
    """

    name = "draw"

    def call(self, ev, args):
        P, G = (ev.value(a) for a in args)
        if not isinstance(P, Discrete):
            raise SelError("draw(P, G) samples from a discrete distribution, e.g. a soft selection %[a] ...")
        idx = jax.random.categorical(ev.draw_key(getattr(ev, "draw_site", 0)),
                                     jnp.log(P.probs), shape=(int(G),))
        return idx if P.support is None else P.support[idx]
