# ---------------------------------------------------------------------------
# SEL runtime prelude: plain JAX helpers used by the generated code.
# Randomness, solvers and reductions mirror the SEL interpreter exactly, so
# compiled programs reproduce interpreted ones (tested differentially).
# ---------------------------------------------------------------------------
import contextlib
import itertools
import math
import operator
import os

import jax
import jax.numpy as jnp
import jax.scipy.optimize  # noqa: F401  (used by bfgs)
import jax.scipy.sparse.linalg  # noqa: F401  (matrix-free newton)
import numpy as np
from jax.experimental import checkify
from jax.flatten_util import ravel_pytree

# what a program's own code calls: the program may have a variable named float
_float, _int, _len, _min, _slice, _os = float, int, len, min, slice, os


def _f32_requested() -> bool:
    """SEL_F32: 1 or true for single precision; unset, 0 or false for double."""
    v = os.environ.get("SEL_F32", "")
    if v.strip().lower() in ("", "0", "false"):
        return False
    if v.strip().lower() in ("1", "true"):
        return True
    raise ValueError(f"SEL_F32 must be 1 or true (single precision), or 0 or false, got {v!r}")


if _f32_requested():
    # single precision: 2-30x faster on GPUs, results match f64 to ~1e-6
    import warnings
    warnings.filterwarnings("ignore", message="Explicitly requested dtype")
else:
    jax.config.update("jax_enable_x64", True)

if os.environ.get("SEL_CACHE", "").strip():
    # SEL_CACHE=<directory>: keep compiled code there, so a later run of the
    # same program on the same machine does not compile it again
    jax.config.update("jax_compilation_cache_dir",
                      os.path.expanduser(os.environ["SEL_CACHE"].strip()))
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)


# ---- context: where randomness comes from --------------------------------

_WINDOW_PAGE = 1 << 30
_INT32_LIMIT = 1 << 31
_LARGE_CHAR_STREAM = 1 << 26


def _fold_ctx(key, k):
    if getattr(k, "ndim", 0) == 1:
        return jax.random.fold_in(jax.random.fold_in(key, k[0]), k[1])
    return jax.random.fold_in(key, k)


class Ctx:
    """seed + the indices of enclosing data rows / iterations, and (for stochastic
    solvers) the step key and minibatch size."""

    def __init__(self, seed=0, noise=(), step=None, batch=None, measure=None):
        self.seed, self.noise, self.step, self.batch = seed, tuple(noise), step, batch
        self.measure = measure

    def push(self, k):
        return Ctx(self.seed, self.noise + (k,), self.step, self.batch, self.measure)

    def stochastic(self, step, batch):
        return Ctx(self.seed, self.noise, step, batch)

    def measured(self, n):
        """Witness measurement on n fixed sampled rows (None: the full data)."""
        return Ctx(self.seed, self.noise, None, None, n) if n else self

    def draw_key(self, site=0, dk=()):
        key = jax.random.fold_in(jax.random.PRNGKey(self.seed), 7919)
        key = jax.random.fold_in(key, int(site))
        for k in self.noise:
            key = _fold_ctx(key, k)
        for k in dk:
            key = _fold_ctx(key, k)
        return key

    def noise_key(self, tag):
        key = self.step if self.step is not None else jax.random.PRNGKey(self.seed)
        key = jax.random.fold_in(key, tag)
        for k in self.noise:
            key = _fold_ctx(key, k)
        return key


# ---- grids ------------------------------------------------------------------

def linspace(a, b, n):
    """n evenly spaced points from a to b, exact wherever the division is:
    an integer grid lands on the integers, so a mask comparing two grids is
    right at the boundary. jnp.linspace rounds the weights first and gives
    linspace(1, 7, 4)[2] = 4.999999999999999."""
    n = int(n)
    if n < 2:
        return jnp.linspace(a, b, n)
    traced = isinstance(a, jax.core.Tracer) or isinstance(b, jax.core.Tracer)
    if not traced:
        # numpy divides as IEEE does; XLA turns x / 49 into x * (1 / 49),
        # and 49 * (1 / 49) is not 1
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        k = np.arange(n, dtype=np.float64).reshape((n,) + (1,) * max(a.ndim, b.ndim))
        v = ((n - 1 - k) * a + k * b) / (n - 1)
        v[0], v[-1] = a, b
        return jnp.asarray(v)
    a, b = jnp.asarray(a, dtype=float), jnp.asarray(b, dtype=float)
    k = jnp.arange(n, dtype=float).reshape((n,) + (1,) * max(a.ndim, b.ndim))
    num = (n - 1 - k) * a + k * b
    v = num / (n - 1)                       # may be one bit off: the reciprocal
    whole = jnp.round(v)                    # exact if it multiplies back exactly
    v = v + jax.lax.stop_gradient(jnp.where(whole * (n - 1) == num, whole - v, 0.0))
    return v.at[0].set(a).at[-1].set(b)


def logspace(a, b, n):
    """Powers of ten at the points of linspace, so whole decades are exact."""
    grid = linspace(a, b, n)
    if isinstance(grid, jax.core.Tracer):
        return 10.0 ** grid
    return jnp.asarray(np.power(10.0, np.asarray(grid, dtype=np.float64)))


# ---- tensors ----------------------------------------------------------------

_linspace, _logspace = linspace, logspace


def ap(a, b):
    """Juxtaposition of tensors: scaling, or contraction of a's last axis with b's first."""
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a * b
    a, b = jnp.asarray(a), jnp.asarray(b)
    if a.ndim == 0 or b.ndim == 0:
        return a * b
    return jnp.tensordot(a, b, axes=1)


# ---- whole-number powers ------------------------------------------------------
# An index has a range that is known before anything runs, so whether 2^k is a
# whole number that fits can be settled from the range, not from values that
# are still being traced. `grid` notes each index it opens here; `whole_bounds`
# reads the smallest and largest value a whole-number expression can take.
_OPEN_INDICES = []          # (the index as the body sees it, lowest, highest)
_FITS = 2 ** 53             # whole numbers below this are exact as reals too


def _noting_index(f, lo, hi):
    """f, with its first argument noted as an index over lo .. hi - 1."""
    try:
        lo, hi = operator.index(lo), operator.index(hi)
    except TypeError:
        return f

    def body(i, *rest):
        _OPEN_INDICES.append((i, lo, hi - 1))
        try:
            return f(i, *rest)
        finally:
            _OPEN_INDICES.pop()
    return body


def whole_bounds(tree):
    """(lowest, highest) of a whole-number expression, or None if it is not
    known to be one. A tree is a value (a whole number, or an open index) or
    (op, tree, tree) for + - * ^, or ("neg", tree)."""
    if isinstance(tree, tuple):
        if tree[0] == "neg":
            x = whole_bounds(tree[1])
            return None if x is None else (-x[1], -x[0])
        x, y = whole_bounds(tree[1]), whole_bounds(tree[2])
        if x is None or y is None:
            return None
        op = tree[0]
        if op == "+":
            return x[0] + y[0], x[1] + y[1]
        if op == "-":
            return x[0] - y[1], x[1] - y[0]
        if op == "*":
            c = [u * v for u in x for v in y]
            return min(c), max(c)
        if op == "^":
            if y[0] < 0 or y[1] > 4096:
                return None
            m = max(abs(x[0]), abs(x[1])) ** y[1]
            return (x[0] ** y[0] if x[0] >= 0 else -m), max(m, 1)
        return None
    if isinstance(tree, bool):
        return None
    if isinstance(tree, (int, np.integer)):
        return int(tree), int(tree)
    for i, lo, hi in reversed(_OPEN_INDICES):
        if i is tree:
            return lo, hi
    if isinstance(tree, (jax.Array, np.ndarray)) and not isinstance(tree, jax.core.Tracer) \
            and tree.ndim == 0 and jnp.issubdtype(tree.dtype, jnp.integer):
        return int(tree), int(tree)             # a whole constant held as an array
    return None


# ---- subscripts ---------------------------------------------------------------
# JAX reads an index past the end as the last entry, silently. A subscript is
# judged as early as it can be: from the range of the indices it is made of;
# else from its values, where they exist (jax.vmap run eagerly carries them);
# else, inside a jit or a scan, by a check that costs nothing there and is made
# to speak by running the computation once more through checkify. `_LOOSE`
# counts the subscripts left to that, so nothing is run twice without cause.
_LOOSE = [0]


def _known(v):
    """The values behind v, batched or not, or None inside a jit or a scan."""
    while isinstance(v, jax.core.Tracer):
        inner = getattr(v, "val", None) if hasattr(v, "batch_dim") else getattr(v, "primal", None)
        if inner is None or inner is v:
            return None
        v = inner
    return np.asarray(v)


def within(i, n, axis, where, tree=None, error=IndexError):
    """Refuse the subscript i, a whole number or an array of them, unless it is
    in -n .. n - 1. `tree` describes i for `whole_bounds`. One rounded with
    floor(...) is still real here: a NaN is in no range, but is 0 once cast."""
    span = whole_bounds(tree)
    if span is not None and -n <= span[0] and span[1] < n:
        return
    says = "{}: index {} is out of bounds for axis {}, which has {} entries"
    v = _known(i)
    if v is not None:
        bad = v[~((v >= -n) & (v < n))]
        if bad.size:
            first = bad.flat[0]
            raise error(says.format(where, int(first) if np.isfinite(first) else float(first), axis, n))
        return
    _LOOSE[0] += 1
    i = jnp.asarray(i)
    where = where.replace("{", "{{").replace("}", "}}")
    if not is_whole_(i):
        checkify.debug_check(~jnp.any(jnp.isnan(i)), says.format(where, "nan", axis, n))
        i = i.astype(jnp.int32)
    ok = (i >= -n) & (i < n)
    text = says.format(where, "{i}", axis, n)
    checkify.debug_check(jnp.all(ok), text, i=jnp.ravel(i)[jnp.argmin(jnp.ravel(ok))] if i.size else 0)


def all_within(mark, run, error=IndexError, args=()):
    """After run(*args) has been computed: raise if a subscript in it was out of
    range. `mark` is `_LOOSE[0]` from before; if it has not moved, every
    subscript was judged on the way."""
    if _LOOSE[0] == mark or isinstance(jnp.zeros(()), jax.core.Tracer):
        return                                  # inside a jit the caller judges

    def once(*a):                               # returned, or a scan whose result nobody reads is dropped
        return [leaf for leaf in jax.tree_util.tree_leaves(run(*a)) if isinstance(leaf, jax.Array)]

    err, _ = jax.jit(checkify.checkify(once, errors=checkify.user_checks))(*args)
    if any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree_util.tree_leaves(err)):
        return                                  # inside an eager vmap, likewise
    text = err.get()
    if text:
        raise error(text.split(" (`check` failed)")[0])


def judged_(run, error=IndexError, args=()):
    """run(*args), refused if a subscript in it is out of range. A loop takes
    what it runs over as arguments: under `ensure_compile_time_eval` one over
    constants is folded away before checkify sees it."""
    mark = _LOOSE[0]
    out = run(*args)
    all_within(mark, run, error, args)
    return out


def scan_(step, carry, start, stop, error=IndexError):
    """jax.lax.scan over start..stop-1, which subscripts are judged by."""
    ts = np.arange(start, stop)         # numpy: under a jit, jnp.arange is a tracer
    lo, hi = (int(ts[0]), int(ts[-1]) + 1) if len(ts) else (0, 0)
    noted = _noting_index(lambda t, c: step(c, t), lo, hi)
    return judged_(lambda c0, ts: jax.lax.scan(lambda c, t: noted(t, c), c0, ts), error,
                   (carry, jnp.asarray(ts)))


def in_chunks(per_row, idx, chunk, error=IndexError):
    """per_row over idx, `chunk` rows at a time, recomputed in the backward pass.
    JAX 0.6 cannot differentiate a jax.checkpoint with a check inside, so the
    checks are taken out of it and made by a pass of their own. That pass has no
    result, so a jit drops it; only the rerun in `all_within` pays for it."""
    def run(idx):
        # New functions on each run, and the trace itself asked for its checks:
        # JAX keeps traces by function, and a kept one does not move _LOOSE.
        # Rows without a check stay clear of checkify, which not all JAX code
        # passes through (a batched while loop does not).
        if not jax.make_jaxpr(lambda k: per_row(k))(idx[0]).effects:
            return jax.lax.map(jax.checkpoint(lambda k: per_row(k)), idx, batch_size=chunk)
        _LOOSE[0] += 1
        quiet = checkify.checkify(lambda k: per_row(k), errors=checkify.user_checks)
        out = jax.lax.map(jax.checkpoint(lambda k: quiet(k)[1]), idx, batch_size=chunk)
        jax.lax.map(lambda k: (per_row(k), None)[1], idx, batch_size=chunk)
        return out

    return judged_(run, error, (idx,))


class Span:
    """The subscript a..b, both ends included; -1 is the last entry."""

    def __init__(self, lo, hi):
        self.lo, self.hi = int(lo), int(hi)

    def cut(self, n, axis, where, error=IndexError):
        """The python slice it is on an axis of n entries."""
        lo, hi = self.lo, self.hi
        if lo < -n or hi >= n:
            raise error(f"{where}: the slice {lo}..{hi} runs past axis {axis}, which has {n} entries")
        # slice(-3, -1 + 1) would be empty (SEL-14)
        lo, hi = lo + n if lo < 0 else lo, hi + n if hi < 0 else hi
        if hi < lo:
            raise error(f"{where}: the slice runs backwards -- it covers rows {lo} to {hi} "
                        f"of axis {axis}")
        return slice(lo, hi + 1)


def ranged(name, lo, hi, reads, where):
    """(lo, hi) for an index with a range of its own, refused where it leaves
    something the index reads: `reads` is (length, offset) for each v[i + offset]."""
    lo, hi = int(lo), int(hi)
    top = min(n - off for n, off in reads)
    if hi > top:
        raise IndexError(f"index '{name}' runs to {hi - 1}, past the end of something "
                         f"it indexes in {where} (length {top})")
    low = max(-off for _, off in reads)
    if lo < low:
        raise IndexError(f"index '{name}' starts at {lo} but {where} needs {name} >= {low}")
    return lo, hi


def pow_(a, b, ta=None, tb=None):
    """a ^ b. Two whole numbers give a whole number where the exponent cannot
    be negative and the answer is sure to fit (below 2^53); otherwise a real:
    2^10 is 1024, 2^k over k: 0..4 is 1 2 4 8 16, but 10^(k - 6) is 1e-6 and
    up and 2^k over k: 0..70 is real throughout. (An integer array raised to a
    negative or a large power is otherwise silently whatever the overflow
    leaves.) ta and tb describe a and b for `whole_bounds`, where the values
    themselves are not known yet."""
    if isinstance(a, (bool, int, float)) and isinstance(b, (bool, int, float)):
        try:
            r = a ** b
        except ZeroDivisionError:               # 0^-1, as an array gives it
            return math.inf
        if isinstance(r, int) and not isinstance(r, bool) and abs(r) >= 2 ** 63:
            return float(r)
        return r
    a, b = jnp.asarray(a), jnp.asarray(b)
    if not (jnp.issubdtype(a.dtype, jnp.integer) and jnp.issubdtype(b.dtype, jnp.integer)):
        return jnp.power(a, b)
    real = jnp.result_type(float)
    if isinstance(a, jax.core.Tracer) or isinstance(b, jax.core.Tracer):
        # values not known yet: decide from what the two sides can be
        ra = _seen_bounds(a) or whole_bounds(ta)
        rb = _seen_bounds(b) or whole_bounds(tb)
        if rb is not None and rb[0] < 0:
            whole = False
        elif ra is not None and rb is not None:
            whole = max(abs(ra[0]), abs(ra[1])) ** rb[1] < _FITS
        elif rb is not None and rb[0] >= 0 and rb[1] <= 1:
            whole = True
        else:
            whole = False
        if whole:
            return jnp.power(a, b)
        return jnp.power(a.astype(real), b.astype(real))
    with np.errstate(all="ignore"):
        f = np.power(np.asarray(a, dtype=float), np.asarray(b, dtype=float))
    if bool(np.all(np.asarray(b) >= 0)) and bool(np.all(np.abs(f) < _FITS)):
        return jnp.power(a, b)
    return jnp.asarray(f, dtype=real)


def _seen_bounds(x):
    """(lowest, highest) of whole numbers that are already known."""
    if isinstance(x, jax.core.Tracer) or x.size == 0:
        return None
    v = np.asarray(x)
    return int(v.min()), int(v.max())


def div_(a, b):
    """a / b for two plain numbers: 1/0 is inf and 0/0 is nan, as they are for
    arrays, where Python would raise."""
    try:
        return a / b
    except ZeroDivisionError:
        return math.nan if a == 0 or a != a else math.copysign(math.inf, a)


def contract(a, b):
    """a . b: full contraction when shapes match, else last axis with first."""
    a, b = jnp.asarray(a), jnp.asarray(b)
    if a.ndim == 0 or b.ndim == 0:
        return a * b
    if a.shape == b.shape:
        # the same inner product as sum(a * b), but as a contraction: under
        # nested vmaps it stays a dot_general (one batched matmul) instead of
        # broadcasting a huge elementwise product -- attention lives on this
        return jnp.tensordot(a, b, axes=a.ndim)
    return jnp.tensordot(a, b, axes=1)


def norm2(x):
    s = jnp.sum(jnp.asarray(x) ** 2)
    return jnp.where(s > 0, jnp.sqrt(jnp.where(s > 0, s, 1.0)), 0.0)


def _table_column(a, j, error=IndexError):
    """Column j of a table."""
    a, j = jnp.asarray(a), int(j)
    if a.ndim > 1:
        within(j, a.shape[1], 1, f"column(A, {j})", error=error)
    return a[:, j]


def _label(logits, label, error=IndexError):
    """The label as a subscript of the logits, refused if there is no such class."""
    label = jnp.asarray(label)
    if jnp.ndim(logits):
        within(label, jnp.shape(logits)[0], 0, "xent(logits, label)", error=error)
    return label.astype(jnp.int32)


def xent(logits, label):
    return -jax.nn.log_softmax(jnp.asarray(logits))[_label(logits, label)]


def layer_norm(x):
    x = jnp.asarray(x)
    mu, var = jnp.mean(x, axis=-1, keepdims=True), jnp.var(x, axis=-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + 1e-5)


def entropy(p):
    p = jnp.asarray(p)
    return -jnp.sum(jnp.where(p > 0, p * jnp.log(jnp.where(p > 0, p, 1.0)), 0.0))


def grid(f, ranges):
    """f over the index grid [lo, hi) x ... (nested vmaps)."""
    return judged_(lambda: _grid(f, ranges))


def _grid(f, ranges):
    (lo, hi), rest = ranges[0], ranges[1:]
    if not rest:
        return jax.vmap(_noting_index(f, lo, hi))(jnp.arange(lo, hi))
    return jax.vmap(_noting_index(lambda i: _grid(lambda *js: f(i, *js), rest), lo, hi))(jnp.arange(lo, hi))


def reduce_over(op, f, ranges):
    return op(grid(f, ranges), axis=tuple(range(len(ranges))))


_QUAD_SCALE = [1]          # compiled requadrature doubles this for one extra evaluation


def _integral_limits(lo, hi):
    lo, hi = float(lo), float(hi)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(f"integral limits must be finite, got {lo}..{hi}")
    return lo, hi


def integrate(f, lo, hi, n=64):
    lo, hi = _integral_limits(lo, hi)
    n = int(n) * int(_QUAD_SCALE[0])
    x, w = np.polynomial.legendre.leggauss(n)
    t = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
    vals = jax.vmap(f)(jnp.asarray(t))
    return jnp.tensordot(jnp.asarray(0.5 * (hi - lo) * w), vals, axes=(0, 0))


def deriv(f):
    def df(t):
        t = jnp.asarray(t, dtype=jnp.float64)
        g = jax.grad(lambda s: jnp.asarray(f(s), dtype=jnp.float64))
        return g(t) if t.ndim == 0 else jax.vmap(g)(t)
    return df


def integrate_box(f, domains, n=32):
    """Tensor-product Gauss-Legendre over a box; f takes one scalar per axis."""
    domains = [_integral_limits(lo, hi) for lo, hi in domains]
    n = int(n) * int(_QUAD_SCALE[0])
    x, w = np.polynomial.legendre.leggauss(n)
    ts = [0.5 * (hi - lo) * x + 0.5 * (hi + lo) for lo, hi in domains]
    ws = [0.5 * (hi - lo) * w for lo, hi in domains]
    P = np.stack([g.ravel() for g in np.meshgrid(*ts, indexing="ij")], axis=1)
    W = np.prod(np.stack([g.ravel() for g in np.meshgrid(*ws, indexing="ij")], axis=1), axis=1)
    vals = jax.vmap(lambda p: f(*p))(jnp.asarray(P))
    return jnp.tensordot(jnp.asarray(W), vals, axes=(0, 0))


def clenshaw(c, x):
    """Sum of c[k] T_k(x) over c's leading axis; trailing axes broadcast with x."""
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


def cheb_fn(C, domains, out=None):
    """A function unknown: a tensor-product Chebyshev series as a callable.
    out=k means a vector-valued unknown (the leading axis of C is the component)."""
    def at1(c, ts):
        v = c
        for (a, b), t in zip(domains, ts):
            v = clenshaw(v, (2.0 * t - a - b) / (b - a))
        return v

    def run(*ts):
        ts = [jnp.asarray(t, dtype=jnp.float64) for t in ts]
        if out is not None:
            return jax.vmap(lambda c: at1(c, ts))(jnp.asarray(C))
        return at1(jnp.asarray(C), ts)

    return run


# ---- functions and modules -----------------------------------------------------

def compose(*fs):
    """f >> g: apply f, then g."""
    def run(x):
        for f in fs:
            x = f(x)
        return x
    run.parts = fs
    return run


def fanout(f, g):
    out = lambda x: (f(x), g(x))
    out.parts = (f, g)
    return out


def stack(make, n):
    """f ** n: n fresh copies (new parameters each), composed."""
    return compose(*[make() for _ in range(int(n))])


def lift(f):
    """map(f): apply a single-vector function to every row (the leading axis)."""
    run = lambda xs: jax.vmap(f)(jnp.asarray(xs))
    run.parts = (f,)
    return run


def par(make, n):
    """par(n, f): n fresh copies applied to the same input, concatenated on the last axis."""
    fs = [make() for _ in range(int(n))]
    run = lambda x: jnp.concatenate([jnp.atleast_1d(jnp.asarray(f(x))) for f in fs], axis=-1)
    run.parts = tuple(fs)
    return run


_SCOPE = [{}]
_IDS = {}      # per-constructor instance counters, so names match the interpreter (lin0, lin1, ...)


@contextlib.contextmanager
def use_params(params):
    _SCOPE.append({**_SCOPE[-1], **params})
    try:
        yield
    finally:
        _SCOPE.pop()


class Module:
    """A layer with parameters; calling it reads them from the current parameter scope."""

    def __init__(self, name, shapes, body):
        self.id = f"{name}{next(_IDS.setdefault(name, itertools.count()))}"
        self.shapes = {k: tuple(int(s) for s in v) for k, v in shapes.items()}
        self.body = body                       # params -> function

    def __call__(self, *args):
        p = _SCOPE[-1].get(self.id)
        if p is None:
            raise RuntimeError(f"no parameters for {self.id}: call inside use_params(...)")
        return self.body(p)(*args)

    def init(self, key):
        """Initial values, one key split per parameter (the interpreter's order)."""
        out = {}
        for k, shape in self.shapes.items():
            key, sub = jax.random.split(key)
            out[k] = (jax.random.normal(sub, shape) / math.sqrt(shape[-1]) if len(shape) >= 2
                      else jnp.zeros(shape))
        return out, key


def modules_in(*objs):
    seen, out = set(), []

    def walk(o):
        if isinstance(o, Module):
            if o.id not in seen:
                seen.add(o.id)
                out.append(o)
            return
        for p in getattr(o, "parts", ()):
            walk(p)
        for p in getattr(o, "modules", ()):
            walk(p)

    for o in objs:
        walk(o)
    return out


def init_modules(mods, key):
    params = {}
    for m in mods:
        params[m.id], key = m.init(key)
    return params


# ---- data -------------------------------------------------------------------

CHUNK_ROWS = 65536      # data sets larger than this are averaged in chunks of CHUNK rows
CHUNK = int(os.environ.get("SEL_CHUNK", 4096))   # rows per chunk: the peak-memory knob


class Data:
    """Rows of one or more arrays; drawing from it averages over rows (or minibatches)."""

    def __init__(self, *arrays):
        self.arrays = tuple(jnp.asarray(a) for a in arrays)
        self.n = int(self.arrays[0].shape[0])

    def take(self, idx):
        return tuple(a[idx] for a in self.arrays)


def _build_window_pages(tokens, width: int, page_step: int = _WINDOW_PAGE):
    """Partition a >= 2^31 (or custom-paged) token stream into overlapping
    int32-addressable JAX pages of at most page_step + width tokens."""
    total = len(tokens)
    n = int(total - width)
    P = int(page_step)
    num_pages = (n + P - 1) // P
    dt = jnp.uint8 if getattr(tokens, "dtype", None) == np.uint8 else jnp.int32
    pages = tuple(
        jnp.asarray(tokens[p * P : min((p + 1) * P, n) + width], dtype=dt)
        for p in range(num_pages)
    )
    return n, P, pages


def _slice_window_pages_pairs(pages, width: int, pairs):
    n = int(width)
    branches = tuple(
        (lambda pg=page: lambda off: (
            jax.lax.dynamic_slice(pg, (off,), (n,)).astype(jnp.int32),
            jax.lax.dynamic_slice(pg, (off + 1,), (n,)).astype(jnp.int32),
        ))()
        for page in pages
    )

    def one(pair):
        x, y = jax.lax.switch(pair[0], branches, pair[1])
        return (x[0], y[0]) if n == 1 else (x, y)

    pairs = jnp.asarray(pairs, dtype=jnp.int32)
    if pairs.ndim == 1:
        return one(pairs)
    return jax.vmap(one)(pairs)


def _sample_rows(D, key, count: int):
    """Uniform row indices in [0, D.n): 1-D array normally, or (count, 2)
    int32 (page, offset) pairs when D is a paged >= 2^31 window set."""
    count = int(count)
    if not getattr(D, "paged", False):
        return jax.random.randint(key, (count,), 0, D.n)
    P = int(D.page_step)
    full, rem = divmod(int(D.n), P)
    if rem == 0:
        kp, ko = jax.random.split(key)
        p = jax.random.randint(kp, (count,), 0, full, dtype=jnp.int32)
        o = jax.random.randint(ko, (count,), 0, P, dtype=jnp.int32)
        return jnp.stack([p, o], axis=-1)
    if full == 0:
        p = jnp.zeros((count,), dtype=jnp.int32)
        o = jax.random.randint(key, (count,), 0, rem, dtype=jnp.int32)
        return jnp.stack([p, o], axis=-1)
    num_pages = full + 1
    k, kp, ko = jax.random.split(key, 3)
    p0 = jax.random.randint(kp, (count,), 0, num_pages, dtype=jnp.int32)
    o0 = jax.random.randint(ko, (count,), 0, P, dtype=jnp.int32)

    def cond(state):
        _, p, o = state
        return jnp.any((p == full) & (o >= rem))

    def step(state):
        ck, p, o = state
        ck, kp2, ko2 = jax.random.split(ck, 3)
        bad = (p == full) & (o >= rem)
        p2 = jax.random.randint(kp2, (count,), 0, num_pages, dtype=jnp.int32)
        o2 = jax.random.randint(ko2, (count,), 0, P, dtype=jnp.int32)
        return ck, jnp.where(bad, p2, p), jnp.where(bad, o2, o)

    _, p, o = jax.lax.while_loop(cond, step, (k, p0, o0))
    return jnp.stack([p, o], axis=-1)


def _take_rows(D, idx):
    if getattr(D, "paged", False):
        return D.take_pairs(idx)
    return D.take(idx)


class Windows(Data):
    """Every window of n tokens and the window one step on, cut on demand."""

    def __init__(self, tokens, n, *, page_step=_WINDOW_PAGE):
        self.width = int(n)
        total = len(tokens)
        self.n = int(total - self.width)
        self.page_step = int(page_step)
        self.paged = bool(total >= _INT32_LIMIT or (self.page_step != _WINDOW_PAGE and self.page_step < self.n))
        if self.paged:
            self._raw = tokens
            _, self.page_step, self.pages = _build_window_pages(tokens, self.width, self.page_step)
        else:
            dt = jnp.uint8 if getattr(tokens, "dtype", None) == np.uint8 else jnp.int32
            self.tokens = jnp.asarray(tokens, dtype=dt)
            self.pages = None
        self._arrays = None

    @classmethod
    def from_pages(cls, pages, n, *, total_tokens, page_step=_WINDOW_PAGE):
        obj = cls.__new__(cls)
        obj.width = int(n)
        obj.n = int(total_tokens) - obj.width
        obj.page_step = int(page_step)
        obj.paged = True
        obj._raw = None
        obj.pages = tuple(jnp.asarray(pg) for pg in pages)
        obj._arrays = None
        return obj

    @property
    def arrays(self):
        if self._arrays is None:
            if self.n >= _INT32_LIMIT:
                raise ValueError(f"cannot materialise all {self.n:,} windows at once")
            self._arrays = self.take(np.arange(self.n, dtype=np.int64) if self.paged else jnp.arange(self.n))
        return self._arrays

    def take_pairs(self, pairs):
        return _slice_window_pages_pairs(self.pages, self.width, pairs)

    def take(self, idx):
        if self.paged:
            arr = np.asarray(idx, dtype=np.int64)
            if arr.ndim == 0:
                q, r = divmod(int(arr), self.page_step)
                return self.take_pairs(jnp.array([q, r], dtype=jnp.int32))
            pairs = np.stack([arr // self.page_step, arr % self.page_step], axis=-1).astype(np.int32)
            return self.take_pairs(jnp.asarray(pairs))
        n = self.width

        def one(k):
            x = jax.lax.dynamic_slice(self.tokens, (k,), (n,)).astype(jnp.int32)
            y = jax.lax.dynamic_slice(self.tokens, (k + 1,), (n,)).astype(jnp.int32)
            return (x[0], y[0]) if n == 1 else (x, y)

        idx = jnp.asarray(idx)
        if idx.ndim == 0:
            return one(idx)
        return jax.vmap(one)(idx)


def expect_data(D, fn, cx, tag):
    """E[row ~ D] fn(row): the mean over all rows, or over a fresh minibatch in stochastic solvers."""
    if cx.step is not None and cx.batch and cx.batch < D.n:
        idx = _sample_rows(D, cx.noise_key(tag), int(cx.batch))
    elif cx.measure and cx.measure < D.n:
        # measure N: a FIXED subsample, so the measured objective is deterministic;
        # chunked like the full path, so memory stays bounded for any N
        key = jax.random.fold_in(cx.noise_key(tag), 1217)
        idx = _sample_rows(D, key, int(cx.measure))
        if int(cx.measure) > CHUNK:
            return jnp.mean(in_chunks(lambda k: jnp.asarray(fn(cx.push(k), *_take_rows(D, k))),
                                      idx, CHUNK), axis=0)
    else:
        if D.n >= _INT32_LIMIT:
            raise ValueError(f"data set has {D.n:,} rows (>= 2^31): add 'measure N' to the via line to "
                             "judge the answer on N sampled rows; 'batch B' only sets how many rows "
                             "each training step reads")
        idx = jnp.arange(D.n)
        if D.n > CHUNK_ROWS:      # bound memory: vectorise in chunks, recompute in the backward pass
            return jnp.mean(in_chunks(lambda k: jnp.asarray(fn(cx.push(k), *_take_rows(D, k))),
                                      idx, CHUNK), axis=0)
    vals = jax.vmap(lambda k, *row: jnp.asarray(fn(cx.push(k), *row)))(idx, *_take_rows(D, idx))
    return jnp.mean(vals, axis=0)


# ---- distributions -------------------------------------------------------------

class Cat:
    """A distribution over a finite set of values (probabilities + optional support)."""

    def __init__(self, probs, support=None):
        self.probs, self.support = probs, support


def widen(v):
    """Small integers widen to int64: SEL arithmetic is real arithmetic, and
    uint8 wraparound (SEL-14) or int32 overflow when squared (SEL-24) is
    never what a program means; the interpreter's to_value exactly."""
    a = np.asarray(v)
    if a.dtype.kind in "iu" and a.dtype.itemsize < 8:
        a = a.astype(np.int64)
    return jnp.asarray(a)


_widen = widen


def is_whole_(v) -> bool:
    """Is v of a whole-number (or boolean) kind?"""
    if isinstance(v, (bool, int, np.integer, np.bool_)):
        return True
    dtype = getattr(v, "dtype", None)
    return dtype is not None and not jnp.issubdtype(dtype, jnp.inexact)


def sub_(v, by_floor, what="", where=""):
    """A subscript: a whole number as it is; a real one only where the program
    rounded it with floor(...) (by_floor); `ck` casts it once it is known to be
    in range. Any other real one is refused, as the interpreter refuses it."""
    if is_whole_(v):
        return v
    if not by_floor:
        raise IndexError(f"{where}: a subscript must be a whole number, and {what} is real; "
                         f"write floor({what}) to round it down")
    return v


def ck(x, idx, where="", trees=()):
    """Checked indexing: a subscript outside its axis raises, as it does in
    the interpreter, instead of letting the JAX gather clamp silently (SEL-22).
    `trees` describes the subscripts for `whole_bounds`."""
    shp = getattr(x, "shape", None)
    if shp is not None:
        idx = list(idx)
        for axis, i in enumerate(idx[:len(shp)]):
            if isinstance(i, Span):
                idx[axis] = i.cut(shp[axis], axis, where)
            elif not isinstance(i, slice):
                within(i, shp[axis], axis, where, trees[axis] if axis < len(trees) else None)
                idx[axis] = i if is_whole_(i) else jnp.asarray(i).astype(jnp.int32)
        idx = tuple(idx)
    return x[idx if len(idx) != 1 else idx[0]]


def vmin(*args):
    """One argument reduces; two stay elementwise, like the interpreter."""
    return jnp.min(jnp.asarray(args[0])) if len(args) == 1 else jnp.minimum(*args)


def vmax(*args):
    return jnp.max(jnp.asarray(args[0])) if len(args) == 1 else jnp.maximum(*args)


def floor_(x):
    x = jnp.asarray(x)
    return x if jnp.issubdtype(x.dtype, jnp.integer) else jnp.floor(x)


# The random stream a program carries itself: xorshift32, bit for bit the same
# in every implementation (GUIDE.md, section 12). A state is a whole number
# from 1 to 2^32 - 1, held as uint32 so that f32 programs keep every bit.

def _rng_word(x):
    x = jnp.asarray(x)
    if not jnp.issubdtype(x.dtype, jnp.integer):
        raise ValueError("rngstep takes a state from rng(seed, n), a whole number; got a real")
    return x.astype(jnp.uint32)


def rngstep(x):
    """The next state, elementwise."""
    x = _rng_word(x)
    x = x ^ (x << 13)
    x = x ^ (x >> 17)
    return x ^ (x << 5)


def rng(seed, n):
    """n starting states: xorshift32's cycle has 2^32 - 1 states, and state k
    is (k + 1) J steps after the seed, where J is the largest number up to
    (2^32 - 1) / (n + 1) with no factor in common with 2^32 - 1. So the n
    streams do not meet for J steps, and no xor of up to 32 neighbouring ones
    is zero: with J a divisor of the cycle, three streams can be a xor b = c."""
    try:
        s, count = int(seed), int(n)
        whole = s == seed and count == n
    except (TypeError, jax.errors.ConcretizationTypeError):
        raise ValueError("rng(seed, n): the seed and n must be constants") from None
    if not (whole and 1 <= s < 2**32):
        raise ValueError(f"rng(seed, n): the seed is a whole number from 1 to 2^32 - 1, got {seed}")
    if not 1 <= count <= 2**20:
        raise ValueError(f"rng(seed, n): n is from 1 to 2^20, got {n}")

    def step(v):
        v ^= (v << 13) & 0xFFFFFFFF
        v ^= v >> 17
        return v ^ ((v << 5) & 0xFFFFFFFF)

    def times(cols, v):         # a step is linear over bits: a matrix, by columns
        out = 0
        for c in cols:
            if v & 1:
                out ^= c
            v >>= 1
        return out

    e = (2**32 - 1) // (count + 1)
    while math.gcd(e, 2**32 - 1) != 1:
        e -= 1
    power, jump = [step(1 << b) for b in range(32)], [1 << b for b in range(32)]
    while e:
        if e & 1:
            jump = [times(power, c) for c in jump]
        power = [times(power, c) for c in power]
        e >>= 1
    out = []
    for _ in range(count):
        s = times(jump, s)
        out.append(s)
    return jnp.asarray(np.array(out, dtype=np.uint32))


def carry_(values):
    """A recurrence's base values, stacked: real, except that rng states stay whole."""
    xs = [jnp.asarray(v) for v in values]
    states = [x.dtype == jnp.uint32 for x in xs]
    if any(states) and not all(states):
        raise ValueError("a recurrence's base values are all rng states, or none is")
    return jnp.stack(xs if any(states) else [jnp.asarray(x, dtype=jnp.float64) for x in xs])


def next_(value, carry):
    """A recurrence's next value, of its base values' kind."""
    if carry.dtype != jnp.uint32:
        return jnp.asarray(value, dtype=jnp.float64)
    value = jnp.asarray(value)
    if value.dtype != jnp.uint32:
        raise ValueError("a recurrence that starts from rng(seed, n) must stay an rng state: "
                         "x[t] = rngstep(x[t-1]); read numbers from it with rngunit(x[t])")
    return value


def reshape_(x, *shape):
    x = jnp.asarray(x)
    dims = tuple(int(d) for d in shape)
    known = int(np.prod([d for d in dims if d != -1])) if dims else 1
    if dims.count(-1) > 1:
        raise ValueError("reshape: at most one size may be -1")
    if -1 in dims:
        if known == 0 or x.size % known != 0:
            raise ValueError(f"reshape: cannot fill the -1 in {dims} from {x.size} entries")
    elif known != x.size:
        raise ValueError(f"reshape: {x.size} entries do not fit the shape {dims}")
    return jnp.reshape(x, dims)


def length(v):
    shape = getattr(v, "shape", None) or jnp.asarray(v).shape
    if not shape:
        raise ValueError("len takes a tensor and returns the size of its leading axis")
    return int(shape[0])


def logdet(S):
    sign, ld = jnp.linalg.slogdet(jnp.asarray(S))
    return jnp.where(sign > 0, ld, jnp.nan)


def probs_of(P):
    return P.probs if isinstance(P, Cat) else P


def softmin(f, lo, hi, temp=1.0):
    """%[a; temp] f(a): the softmax of -f / temp over a in [lo, hi)."""
    p = jax.nn.softmax(-jax.vmap(f)(jnp.arange(lo, hi)) / temp)
    return Cat(p, jnp.arange(lo, hi)) if lo else p


def expect_cat(P, fn):
    p = probs_of(P)
    support = P.support if isinstance(P, Cat) else None
    js = jnp.arange(p.shape[0])
    vals = jax.vmap(lambda j: jnp.asarray(fn(j if support is None else support[j])))(js)
    return jnp.tensordot(p, vals, axes=(0, 0))


def draw(P, G, cx, site=0, dk=()):
    """G samples from a discrete distribution, fixed for this context.

    site numbers the call in the program, and dk carries the enclosing call
    sites and row indices, so separate draws are independent (SEL-17)."""
    idx = jax.random.categorical(cx.draw_key(site, dk), jnp.log(probs_of(P)), shape=(int(G),))
    return idx if not isinstance(P, Cat) or P.support is None else P.support[idx]


class Normal:
    def __init__(self, mu=0.0, sigma=1.0):
        self.mu, self.sigma = mu, sigma


def N(mu=0.0, sigma=1.0):
    return Normal(mu, sigma)


def U(a, b):
    if isinstance(a, int) and isinstance(b, int):
        n = b - a + 1
        return Cat(jnp.ones(n) / n, jnp.arange(a, b + 1))
    raise NotImplementedError("continuous U(a, b) is not compiled yet")


def logdensity(D, x):
    if isinstance(D, Normal):
        x, mu, s = jnp.asarray(x), jnp.asarray(D.mu), jnp.asarray(D.sigma)
        z = (x - mu) / s
        return jnp.sum(-0.5 * z * z - jnp.log(s) - 0.5 * jnp.log(2 * jnp.pi) * jnp.ones_like(z))
    k = jnp.asarray(x)
    if isinstance(D, Cat) and D.support is not None:
        k = k - D.support[0]
    return jnp.log(probs_of(D)[k.astype(jnp.int32)])


def expect_normal(D, shape, fn, cx, tag, samples):
    if shape is None:    # z ~ N(mu, s): the draw's shape is the parameters' broadcast
        shape = jnp.broadcast_shapes(jnp.shape(D.mu), jnp.shape(D.sigma))
    key = cx.noise_key(tag)
    eps = jax.random.normal(key, (int(samples),) + tuple(shape))
    draws = jnp.asarray(D.mu) + jnp.asarray(D.sigma) * eps
    vals = jax.vmap(lambda k, z: jnp.asarray(fn(cx.push(k), z)))(jnp.arange(int(samples)), draws)
    return jnp.mean(vals, axis=0)


def KL(p, q):
    if callable(p):      # bare N: the standard normal
        p = p()
    if callable(q):
        q = q()
    mp, sp = jnp.asarray(p.mu), jnp.asarray(p.sigma)
    mq, sq = jnp.asarray(q.mu), jnp.asarray(q.sigma)
    shape = jnp.broadcast_shapes(mp.shape, sp.shape, mq.shape, sq.shape)
    kl = jnp.log(sq / sp) + (sp ** 2 + (mp - mq) ** 2) / (2 * sq ** 2) - 0.5
    return jnp.sum(jnp.broadcast_to(kl, shape))


# ---- solvers ------------------------------------------------------------------

def _min_norm(a, b):
    """Least-squares solve by SVD: exact on nonsingular systems, no junk along
    null directions of gauge-singular ones."""
    u, s, vt = jnp.linalg.svd(a, full_matrices=False)
    tol = jnp.finfo(a.dtype).eps * max(a.shape) * s[0]
    si = jnp.where(s > tol, 1.0 / s, 0.0)
    return vt.T @ (si * (u.T @ b))


def _newton_root(g, x0):
    # stops when the residual is at the floor; the interpreter's newton_solve
    def step(carry):
        z, k = carry
        return z - _min_norm(jax.jacobian(g)(z), g(z)), k + 1

    def keep_going(carry):
        z, k = carry
        return (k < 30) & (jnp.linalg.norm(g(z)) > 1e-12 * (1.0 + jnp.linalg.norm(z)))

    return jax.lax.while_loop(keep_going, step, (x0, 0))[0]


def _descent_direction(h, gz):
    """|H|^-1 g: Newton where the curvature is positive, downhill where it is
    negative, and zero along null directions. The signed inverse can go
    downhill overall while climbing to a maximum along one direction."""
    e, v = jnp.linalg.eigh(0.5 * (h + h.T))
    a = jnp.abs(e)
    keep = a > jnp.finfo(h.dtype).eps * h.shape[0] * jnp.max(a)
    return v @ (jnp.where(keep, 1.0 / jnp.where(keep, a, 1.0), 0.0) * (v.T @ gz))


def _escape_saddle(f, g, z):
    """A start that is already stationary where the curvature is negative (a
    saddle or a maximum: z = 0 for (z^2 - 1)^2) gives a descent nothing to
    follow. Step off it along the most negative curvature, to the lower
    side; any other start is returned as it is (F281)."""
    gz = g(z)
    stat = jnp.linalg.norm(gz) <= 1e-11 * (1.0 + jnp.abs(f(z)))
    h = jax.jacobian(g)(z)
    e, v = jnp.linalg.eigh(0.5 * (h + h.T))
    neg = e[0] < -1e-10 * jnp.maximum(1.0, jnp.max(jnp.abs(e)))
    d = v[:, 0]
    step_size = 1e-3 * jnp.maximum(1.0, jnp.linalg.norm(z))
    zp, zm = z + step_size * d, z - step_size * d
    best = jnp.where(f(zp) <= f(zm), zp, zm)
    return jnp.where(stat & neg, best, z)


def _descent_root(f, g, x0):
    """Damped Newton on f (Armijo backtracking, every curvature taken as
    positive, gradient fallback when no direction is left), so the root is a
    minimum, not any stationary point (SEL-2); the interpreter's
    descent_solve exactly, stopping at stationarity."""
    ts = 2.0 ** -jnp.arange(14.0)

    def step(carry):
        z, _ = carry
        gz = g(z)
        d = _descent_direction(jax.jacobian(g)(z), gz)
        slope = jnp.vdot(gz, d)
        d = jnp.where(slope > 0, d, gz)
        slope = jnp.where(slope > 0, slope, jnp.vdot(gz, gz))
        fz = f(z)
        cand = z - ts[:, None] * d
        fv = jax.vmap(f)(cand)
        ok = fv <= fz - 1e-4 * ts * slope
        k = jnp.argmax(ok)
        return jnp.where(jnp.any(ok), cand[k], z), carry[1] + 1

    def keep_going(carry):
        z, k = carry
        return (k < 40) & (jnp.linalg.norm(g(z)) > 1e-11 * (1.0 + jnp.abs(f(z))))

    return jax.lax.while_loop(keep_going, step, (_escape_saddle(f, g, x0), 0))[0]


_INNER = []     # while solve() measures its answer: the nested solves met there


def _note_inner(z, residual, fz):
    """Record a nested solve that ran on concrete values, for solve() to
    judge: its forward solve has an iteration limit and may stop short."""
    if _INNER and not isinstance(z, jax.core.Tracer):
        _INNER[-1].append((float(jnp.linalg.norm(residual(z))), float(fz(z))))


def solve_implicit(f, x0):
    """A nested selection: argmin of smooth unconstrained f from x0, found by
    damped Newton and differentiable by the implicit function theorem
    (custom_root)."""
    g = jax.grad(f)
    z = jax.lax.custom_root(g, jnp.ravel(jnp.asarray(x0, dtype=jnp.float64)),
                            lambda gf, x: _descent_root(f, gf, x),
                            lambda gf, y: _min_norm(jax.jacobian(gf)(y), y))
    _note_inner(z, g, f)
    return z


def solve_kkt(f, ceq, x0):
    """A nested selection with equality constraints: Newton on the smooth KKT
    system [grad f + A^T lam; c(x)] = 0, differentiable via custom_root."""
    x0 = jnp.ravel(jnp.asarray(x0, dtype=jnp.float64))
    n = x0.size
    m = jnp.ravel(ceq(x0)).size

    def kkt(z):
        x, lam = z[:n], z[n:]
        gL = jax.grad(f)(x) + jax.jacobian(lambda v: jnp.ravel(ceq(v)))(x).T @ lam
        return jnp.concatenate([gL, jnp.ravel(ceq(x))])

    z0 = jnp.concatenate([x0, jnp.zeros(m)])

    def kkt_solve(gf, w0):
        # descend first on an augmented Lagrangian ladder, then polish on the
        # KKT system, kept only in the same basin: Newton alone lands on any
        # stationary point, a maximum as happily as the minimum (SEL-19); the
        # interpreter's nested constrained solve exactly
        xx, lam = w0[:n], jnp.zeros(m)
        for rho in (10.0, 100.0, 1000.0):
            def phi(v, lam=lam, rho=rho):
                r = jnp.ravel(ceq(v))
                return f(v) + lam @ r + 0.5 * rho * jnp.sum(r * r)
            xx = _descent_root(phi, jax.grad(phi), xx)
            lam = lam + rho * jnp.ravel(ceq(xx))
        za = jnp.concatenate([xx, lam])
        zp = _newton_root(gf, za)
        ok = (jnp.linalg.norm(gf(zp)) <= 1e-8 * (1.0 + jnp.linalg.norm(zp))) \
            & (f(zp[:n]) <= f(xx) + 1e-9 * (1.0 + jnp.abs(f(xx))))
        return jnp.where(ok, zp, za)

    z = jax.lax.custom_root(kkt, z0, kkt_solve,
                            lambda gf, y: _min_norm(jax.jacobian(gf)(y), y))
    return z[:n]


def solve_eq(f, ceq, x0):
    """A top-level equality-constrained minimum: Newton on the KKT system."""
    x0 = jnp.ravel(jnp.asarray(x0, dtype=jnp.float64))
    n = x0.size
    m = jnp.ravel(ceq(x0)).size

    def kkt(z):
        x, lam = z[:n], z[n:]
        gL = jax.grad(f)(x) + jax.jacobian(lambda v: jnp.ravel(ceq(v)))(x).T @ lam
        return jnp.concatenate([gL, jnp.ravel(ceq(x))])

    z = _newton_root(jax.jit(kkt), jnp.concatenate([x0, jnp.zeros(m)]))
    x = z[:n]
    res = float(jnp.linalg.norm(kkt(z)))
    viol = float(jnp.max(jnp.abs(jnp.ravel(ceq(x))), initial=0.0))
    return x, {"method": "newton (kkt)", "iterations": 30, "converged": res <= 1e-8,
               "grad_norm": res, "violation": viol}


def each_player(f, x, y):
    """Is a game's level point (x, y) one neither player would leave: f(., y)
    at a minimum in x and f(x, .) at a maximum in y? (verdict, note), the
    verdict True, False, or None where the look could not decide.

    The gradient that is left there is a tolerance, not a slope to follow, so
    each player is asked about f less its linear part: in x . y neither has
    curvature, and the origin is the answer."""
    scale = 1.0 + abs(float(f(x, y)))
    sides = ((lambda z: f(z, y), x, "first", "minimum"), (lambda z: -f(x, z), y, "second", "maximum"))
    searched = False
    for g, at, who, what in sides:
        shape, at = jnp.shape(at), jnp.ravel(jnp.asarray(at, dtype=jnp.float64))
        row = lambda z, g=g, shape=shape: g(z.reshape(shape))
        slope = jax.grad(row)(at)
        level = jax.jit(lambda z, row=row, at=at, slope=slope: row(z) - slope @ (z - at))
        note = (f"the gradient vanishes but the {who} player's choice is not a {what}: with the "
                "other's held, a move from here is better -- try another start")
        if at.size > SADDLE_DENSE_MAX:
            H, searched = None, True
            if escape_direction(level, at) is not None:
                return False, note
        else:
            H = np.asarray(_dense_hessian(level)(at))
            if not np.all(np.isfinite(H)):
                return None, UNCHECKED_NOTE.format("")
            lam = np.linalg.eigvalsh(0.5 * (H + H.T))
            if lam[0] < -max(1e-5 * float(np.max(np.abs(lam))), 1e-10 * scale):
                return False, note
        hit = lower_point(lambda z: float(level(jnp.asarray(z))), None, np.asarray(at), hessian=H)
        if hit is not None and hit[2] - hit[1] > 1e-12 * scale:
            return False, note
    return (None, SEARCHED_NOTE.format("")) if searched else (True, "")


def gda_scan(f, x0, y0, lr, steps, kinks=()):
    """A min-max game: alternating gradient descent-ascent as one lax.scan
    (the minimiser moves first, the maximiser responds -- the interpreter's
    update order exactly)."""
    mark = _LOOSE[0]
    gx, gy = jax.grad(f, argnums=0), jax.grad(f, argnums=1)

    def step(c, _):
        x, y = c
        x = x - lr * gx(x, y)
        y = y + lr * gy(x, y)
        return (x, y), None

    (x, y), _ = jax.jit(lambda c: jax.lax.scan(step, c, None, length=int(steps)))((
        jnp.asarray(x0, dtype=jnp.float64), jnp.asarray(y0, dtype=jnp.float64)))
    gn = float(max(jnp.linalg.norm(gx(x, y)), jnp.linalg.norm(gy(x, y))))
    all_within(mark, lambda: f(x, y))
    info = {"method": "gda", "iterations": int(steps),
            "converged": gn <= 1e-6 * (1.0 + abs(float(f(x, y)))) or None,
            "grad_norm": gn, "caveats": []}
    if kinks:
        info["caveats"].append("non-smooth objective under a gradient method")
        info["converged"], info["note"] = None, KINK_NOTE.format(", ".join(kinks))
    elif info["converged"]:
        info["converged"], info["note"] = (each_player(f, x, y) if jax.config.jax_enable_x64
                                           else (None, UNCHECKED_NOTE.format("")))
        if info["converged"] is None:
            info["caveats"].append("saddle check skipped")
    return x, y, info


def solve_al(f, res_eq, res_ineq, x0, inner="newton", outer=25):
    """Augmented Lagrangian around a smooth inner solver (the interpreter's
    constrained() loop): minimise f subject to res_eq = 0 and res_ineq <= 0."""
    x0 = jnp.asarray(x0, dtype=jnp.float64)
    eq0 = jnp.ravel(jnp.asarray(res_eq(x0), dtype=jnp.float64)) if res_eq else jnp.zeros(0)
    in0 = jnp.ravel(jnp.asarray(res_ineq(x0), dtype=jnp.float64)) if res_ineq else jnp.zeros(0)

    def penalty(val, eq, ineq, lam, mu, rho):
        val = val + lam @ eq + 0.5 * rho * (eq @ eq)
        return val + (jnp.sum(jnp.maximum(0.0, mu + rho * ineq) ** 2) - jnp.sum(mu ** 2)) / (2 * rho)

    def L(z, lam, mu, rho):
        eq = jnp.ravel(jnp.asarray(res_eq(z), dtype=jnp.float64)) if res_eq else jnp.zeros(0)
        ineq = jnp.ravel(jnp.asarray(res_ineq(z), dtype=jnp.float64)) if res_ineq else jnp.zeros(0)
        return penalty(f(z), eq, ineq, lam, mu, rho)

    solver = {"newton": newton, "lbfgs": lbfgs}.get(inner, newton)
    lam, mu, rho = jnp.zeros(eq0.size), jnp.zeros(in0.size), 10.0
    x, total, prev, info, viol = x0, 0, np.inf, {}, np.inf
    for _ in range(int(outer)):
        x, info = solver(lambda z: L(z, lam, mu, jnp.asarray(rho)), x)
        total += info["iterations"]
        eq = jnp.ravel(jnp.asarray(res_eq(x), dtype=jnp.float64)) if res_eq else jnp.zeros(0)
        ineq = jnp.ravel(jnp.asarray(res_ineq(x), dtype=jnp.float64)) if res_ineq else jnp.zeros(0)
        viol = float(max(jnp.max(jnp.abs(eq), initial=0.0), jnp.max(ineq, initial=0.0)))
        lam = lam + rho * eq
        mu = jnp.maximum(0.0, mu + rho * ineq)
        # complementary slackness: a multiplier on a constraint that is not
        # tight is objective left on the table, so feasible is not yet done
        gap = float(jnp.sum(mu * jnp.maximum(0.0, -ineq)))
        slack_ok = grad_converged(gap, float(f(x)))
        if viol < 1e-9 and slack_ok:
            break
        if viol > 0.25 * prev and viol >= 1e-9:
            rho *= 10.0
        prev = viol
    info["iterations"] = total
    info["violation"] = max(viol, 0.0)
    info["mult"] = (lam, mu)
    if not slack_ok:
        info["converged"] = False
    if viol > 1e-6 and rho >= 1e6:
        info["infeasible"] = True
        info["converged"] = False
    return x, info


def grad_converged(gn, fx, tol=1e-6):
    """Small gradient relative to |f|, capped so an unbounded objective's huge
    |f| cannot make any gradient look small; same test as the interpreter."""
    return (np.isfinite(gn) and np.isfinite(fx)
            and gn <= max(1e-9, min(tol * (1.0 + abs(fx)), 1e-3)))


def _hessian_blocks(g, x, block=8):
    """Dense Hessian from forward tangents in blocks: shared primal work
    within a block, memory capped at `block` tangents."""
    n = x.size
    nb = -(-n // block)
    pad = nb * block - n
    T = jnp.concatenate([jnp.eye(n), jnp.zeros((pad, n))]) if pad else jnp.eye(n)
    blk = lambda V: jax.vmap(lambda v: jax.jvp(g, (x,), (v,))[1])(V)
    return jax.lax.map(blk, T.reshape(nb, block, n)).reshape(nb * block, n)[:n]


def _dense_hessian(f):
    """A dense Hessian with bounded peak memory (see _hessian_blocks)."""
    def H(x):
        if x.size <= 64:
            return jax.hessian(f)(x)
        return _hessian_blocks(jax.grad(f), x)
    return H


def gradient_and_hessian(f, x, block=8):
    """(gradient, dense Hessian) of f at x: _hessian_blocks's forward tangents
    of the gradient, whose primal output is the gradient itself, so it costs
    no second pass."""
    x = jnp.asarray(x, dtype=jnp.float64)
    g = jax.grad(f)
    n = x.size
    nb = -(-n // block)
    T = jnp.concatenate([jnp.eye(n), jnp.zeros((nb * block - n, n))])
    blk = lambda V: jax.vmap(lambda v: jax.jvp(g, (x,), (v,)))(V)
    G, H = jax.lax.map(blk, T.reshape(nb, block, n))
    return np.asarray(G[0, 0]), np.asarray(H.reshape(nb * block, n)[:n])


def escape_direction(f, x, project=None, steps=96):
    """Look for a direction of clearly negative curvature of f at x, where the
    Hessian is too large to assemble: Lanczos on Hessian-vector products from
    a random start. Returns a unit vector, or None.

    One-sided on purpose. A direction it returns proves a saddle, because its
    curvature is measured. None means only that this many products found no
    such direction, which is not evidence that a point is a minimum.
    `project` restricts the search to a subspace (active constraints)."""
    x = jnp.asarray(x, dtype=jnp.float64)
    keep = project or (lambda v: v)
    product = jax.jit(lambda v: jax.jvp(jax.grad(f), (x,), (v,))[1])

    def hv(v):
        return keep(np.asarray(product(jnp.asarray(v)), dtype=np.float64))

    q = keep(np.random.default_rng(0).standard_normal(x.size))
    size = float(np.linalg.norm(q))
    if size == 0.0:
        return None
    Q, diag, off = [q / size], [], []
    for k in range(min(int(steps), x.size)):
        w = hv(Q[k])
        if not np.all(np.isfinite(w)):
            return None
        diag.append(float(w @ Q[k]))
        basis = np.array(Q)
        for _ in range(2):                  # full reorthogonalization, twice
            w = w - basis.T @ (basis @ w)
        b = float(np.linalg.norm(w))
        done = k + 1 == min(int(steps), x.size) or b <= 1e-12 * (max(map(abs, diag)) + 1e-300)
        if done or k % 8 == 7:
            T = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
            lam, vec = np.linalg.eigh(T)
            # the bar curvature_verdict calls a saddle by: symmetry modes sit
            # near -1e-8 relative in floating point and are no escape
            bar = -1e-5 * float(np.max(np.abs(lam)))
            if lam[0] < bar:
                v = keep(basis.T @ vec[:, 0])
                v /= np.linalg.norm(v)
                if float(v @ hv(v)) < bar:
                    return v
        if done:
            return None
        off.append(b)
        Q.append(w / b)
    return None


SADDLE_NOTE = ("the gradient vanishes but this is a saddle point, not a {}: "
               "the Hessian has a negative curvature direction -- try seeds 0..9 "
               "or an explicit start (start x: v0 on the strategy line)")


SADDLE_DENSE_MAX = 2048    # Hessians up to here are diagonalized; beyond, saddles are searched for
SEARCHED_NOTE = ("a search for a saddle{} found none, but there are too many "
                 "unknowns to rule one out")
ONE_SIDED_NOTE = ("a search for a saddle found none, but too many constraints are tight "
                  "with no force on them to rule one out")
FAR_NOTE = ("stopped early: the Newton step from here is still {:.2g} of the solution's size "
            "-- rescale the objective")
TAIL_NOTE = ("the objective falls or stays level out to ten times this value, so {:.5g} is where the "
             "gradient fell under the tolerance on a flat tail, not a determined value")
LOWER_NOTE = ("a feasible point next to this one has objective {:.9g} against {:.9g} here, "
              "so this is not a local optimum -- try another start, or rescale the objective")
KINK_NOTE = ("the objective is not smooth ({}), so the tests for convergence and for a saddle "
             "are unreliable -- check the solution directly")
UNCHECKED_NOTE = "the saddle check{} did not run, so the point may be a saddle"


def second_order(f, x, kind: str, H=None):
    """(verdict, note) at an unconstrained stationary point, at any size:
    curvature_verdict where the Hessian can be diagonalized, and a one-sided
    search beyond. "searched" means the search found no way down, which is
    not evidence that there is none; None means no check ran to its end."""
    if H is not None or np.size(x) <= SADDLE_DENSE_MAX:
        return curvature_verdict(f, x, kind, H=H)
    if escape_direction(f, x) is None:
        return "searched", SEARCHED_NOTE.format("")
    return "saddle", SADDLE_NOTE.format("maximum" if kind in ("argmax", "max") else "minimum")


FACES_WORK = 3e8           # faces x unknowns^3: up to here a cone is decided exactly


def way_down(evals, evecs, bar, attempt=0):
    """The nudge off a saddle: the steepest escape first. If that only led to
    another saddle, every escape at once -- a point that is a maximum in many
    directions would otherwise cost one retry for each."""
    evals, evecs = np.asarray(evals), np.asarray(evecs)
    if attempt == 0:
        return evecs[:, 0]
    k = int(np.sum(evals < bar))
    mix = evecs[:, :k] @ np.random.default_rng(0).choice([-1.0, 1.0], k)
    return mix / np.linalg.norm(mix)


def cone_way_down(S, A):
    """A direction y with A y <= 0 and y.S y < 0, where one-sided constraints
    (rows of A) leave a cone and not a subspace: (y | None, decided).

    On the unit sphere the lowest y.S y in the cone lies inside some face, the
    rows that hold there being equalities, and is an eigenvector of S within
    that face. So the eigenvectors of every face are all there is to try, and
    finding none proves there is none. The faces double with each row; where
    they are too many, a projected descent looks for a direction and finding
    none proves nothing (decided is False)."""
    S, A = np.asarray(S, dtype=np.float64), np.asarray(A, dtype=np.float64)
    n, m = S.shape[0], A.shape[0]
    ev, Q = np.linalg.eigh(0.5 * (S + S.T))
    size = float(np.max(np.abs(ev)))
    bar = -1e-8 * max(1.0, size)
    if ev[0] >= bar:
        return None, True
    A = A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-300)
    best, by = bar, None
    if 2.0 ** m * max(n, 20) ** 3 <= FACES_WORK:
        for held in itertools.chain.from_iterable(
                itertools.combinations(range(m), k) for k in range(m + 1)):
            B = np.eye(n)
            if held:
                sv, Vt = np.linalg.svd(A[list(held)], full_matrices=True)[1:]
                B = Vt[int(np.sum(sv > 1e-10)):]
            if not B.shape[0]:
                continue
            lam, V = np.linalg.eigh(B @ S @ B.T)
            for i in np.flatnonzero(lam < best):
                y = B.T @ V[:, i]
                for y in (y, -y):
                    if lam[i] < best and np.all(A @ y <= 1e-9):
                        best, by = lam[i], y
        return by, True
    try:
        from scipy.optimize import nnls
    except ImportError:
        return None, False
    tries = [sg * q for q in Q.T[: min(8, n)] for sg in (1, -1)]
    tries += list(np.random.default_rng(0).normal(size=(16, n)))
    for y in tries:
        for _ in range(60):
            y = y - A.T @ nnls(A.T, y)[0]
            r = np.linalg.norm(y)
            if r < 1e-9:
                break
            y = y / r
            q = float(y @ S @ y)
            if q < best:
                best, by = q, y
            y = y - S @ y / size
    return by, by is not None


def constrained_second_order(f, x, res_eq=None, res_ineq=None, bounds=None, mult=None, attempt=0):
    """(verdict, note, way down) at a constrained stationary point:
    second_order on the directions the constraints leave free. Equalities, and
    tight inequalities that push back, leave their tangent space, where the
    Lagrangian's curvature counts. A tight inequality with no multiplier
    pushes back on nothing: the objective is level across it, so it blocks one
    side only, and what it leaves is a cone. Active simple bounds likewise.
    `mult` is the solver's (lam, mu); without it they are fitted here.

    "clear": the curvature is positive in every free direction. "flat": it is
    nowhere negative, and zero somewhere. "searched" and None: not decided."""
    x = jnp.asarray(x, dtype=jnp.float64)
    n = x.size
    where = " along the constraints"
    saddle = ("the gradient vanishes but this is a saddle: negative curvature"
              + where + " -- try an explicit start (start x: v0 on the strategy line)")
    small = 1e-6 * (1.0 + abs(float(f(x))))
    if bounds is not None:
        lo, hi = (np.asarray(b, dtype=np.float64) for b in bounds)
        at, tol = np.asarray(x), 1e-6 * (1.0 + np.abs(np.asarray(x)))
        g = np.asarray(jax.grad(f)(x))
        low, high = at <= lo + tol, at >= hi - tol
        weak = (low ^ high) & (np.abs(g) <= small)      # both: pinned, lo = hi
        free = ~(low | high)
        lagrangian = f
        loose = np.flatnonzero(free | weak)             # what no force holds
        basis = None
        tight_at = np.flatnonzero(weak[loose])
        A = np.zeros((tight_at.size, loose.size))
        A[np.arange(tight_at.size), tight_at] = np.where(low[loose][tight_at], -1.0, 1.0)
        none_free = loose.size == 0
        keep = free.astype(np.float64)
        project = lambda v: v * keep
    else:
        flat = lambda r, z: jnp.ravel(jnp.asarray(r(z), dtype=jnp.float64)) if r else jnp.zeros(0)
        slack = np.asarray(flat(res_ineq, x))
        tight = slack > -1e-6 * (1.0 + np.abs(slack))
        if mult is not None and tight.size:
            tight |= np.asarray(mult[1]) > small    # it pushes back: tight, if not to the last digit
        tight = np.flatnonzero(tight)
        held = lambda z: jnp.concatenate([flat(res_eq, z), flat(res_ineq, z)[tight]])
        J = np.asarray(jax.jacobian(held)(x), dtype=np.float64).reshape(-1, n)
        if mult is None:
            lam = np.linalg.lstsq(J.T, -np.asarray(jax.grad(f)(x)), rcond=None)[0]
        else:
            lam = np.concatenate([np.asarray(mult[0]), np.asarray(mult[1])[tight]])
        weak = np.arange(lam.size) >= lam.size - tight.size
        weak &= lam <= small
        lam_ = jnp.asarray(lam)
        lagrangian = lambda z: f(z) + lam_ @ held(z)

        def tangent(rows):
            S, Vt = np.linalg.svd(rows, full_matrices=n <= SADDLE_DENSE_MAX)[1:]
            rank = int(np.sum(S > (S[0] if S.size else 0.0) * 1e-10))
            return rank, Vt

        rank, Vt = tangent(J if n > SADDLE_DENSE_MAX else J[~weak])
        none_free = rank == n
        project = lambda v: v - Vt[:rank].T @ (Vt[:rank] @ v)
        basis = Vt[rank:]
        A = J[weak] @ basis.T if n <= SADDLE_DENSE_MAX else J[weak]
    if none_free:
        return "clear", "", None
    if n > SADDLE_DENSE_MAX:
        v = escape_direction(lagrangian, x, project)
        if v is None:
            return "searched", SEARCHED_NOTE.format(where), None
        return "saddle", saddle, v
    H = np.asarray(jax.jit(_dense_hessian(lagrangian))(x), dtype=np.float64)
    H = H[np.ix_(loose, loose)] if basis is None else basis @ H @ basis.T
    if not np.all(np.isfinite(H)):
        return None, "", None
    H = 0.5 * (H + H.T)

    def whole(y):
        if basis is not None:
            return basis.T @ y
        v = np.zeros(n)
        v[loose] = y
        return v

    evals, evecs = np.linalg.eigh(H)
    size = max(1.0, float(np.max(np.abs(evals))))
    if evals[0] >= -1e-8 * size:
        return ("clear" if evals[0] > 1e-8 * size else "flat"), "", None
    if not A.shape[0]:
        return "saddle", saddle, whole(way_down(evals, evecs, -1e-8 * size, attempt))
    y, decided = cone_way_down(H, A)
    if y is not None:
        return "saddle", saddle, whole(y)
    if not decided:
        return "searched", ONE_SIDED_NOTE, None
    return "flat", "", None


def curvature_verdict(F, x, kind: str, H=None):
    """Second-order evidence at the returned point. Returns (verdict, note).

    An ill-conditioned basis is not a flat objective, so eigenvalue ratios
    alone cannot decide (a resolved spectral problem reaches lambda_min /
    lambda_max ~ 1e-9 while strictly convex), and a near-null eigenvalue is
    not trustworthy either way: assembly round-off lifts an exact symmetry's
    zero above any fixed tolerance. Three stages: Jacobi-scale the Hessian
    (D^-1/2 H D^-1/2 removes basis-induced spread, keeps true null directions
    null); accept only clearly positive curvature outright; and in the grey
    zone ask the objective itself along the softest direction at two step
    sizes, t and t/10. True quadratic curvature scales the second difference
    by ~100; a straight step leaving a curved valley (or a quartic bottom)
    scales it by ~10,000, and only the quadratic case counts as a rise -- a
    curved valley of minimisers would otherwise read as rising at any single
    step size."""
    x = jnp.asarray(x, dtype=jnp.float64)
    if H is None:
        H = _dense_hessian(lambda z: F(z))(x)
    H = np.atleast_2d(np.asarray(H))
    n = H.shape[0]
    if not np.all(np.isfinite(H)):
        return None, ""
    which = "maximum" if kind in ("argmax", "max") else "minimum"
    d = np.diag(H)
    s = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 1.0)
    Hs = (H * s[:, None]) * s[None, :]
    lam, vec = np.linalg.eigh(0.5 * (Hs + Hs.T))
    lmax = float(np.max(np.abs(lam))) + 1e-300
    tol = 1e3 * np.finfo(np.float64).eps * max(n, 4) * lmax
    lmin = float(lam[0])
    if lmin < -1e-5 * lmax:
        # confidently negative curvature. The band down to -1e-5 relative
        # goes to the directional test instead: a symmetric objective (a
        # Thomson sphere, with one zero mode per point radius and three
        # per rotation) parks its symmetry modes near -1e-8 relative in
        # floating point, and calling those saddles branded a true local
        # minimum NOT CONVERGED. A real escape direction survives the
        # directional probe; a symmetry direction is flat along it.
        return "saddle", SADDLE_NOTE.format(which)
    if lmin > 1e-8 * lmax:
        return "strict", (f"a strict local {which}: the Hessian at the solution is positive "
                          "definite; global optimality is still not checked")
    ratio = lmin / lmax
    v = s * vec[:, 0]
    nv = float(np.linalg.norm(v))
    if nv > 0:
        v = jnp.asarray(v / nv)
        t = 1.0 + float(jnp.linalg.norm(x))
        try:
            f0 = float(F(x))
            fp, fm = float(F(x + t * v)), float(F(x - t * v))
            fp1, fm1 = float(F(x + 0.1 * t * v)), float(F(x - 0.1 * t * v))
            if all(map(np.isfinite, (f0, fp, fm, fp1, fm1))):
                d2 = fp + fm - 2.0 * f0
                d21 = fp1 + fm1 - 2.0 * f0
                floor = 64 * np.finfo(np.float64).eps * (1.0 + abs(f0) + abs(fp) + abs(fm))
                floor1 = 64 * np.finfo(np.float64).eps * (1.0 + abs(f0) + abs(fp1) + abs(fm1))
                # the two fixed steps miss a saddle whose escape valley
                # turns up again within them (a small negative quadratic
                # under a large quartic, review F59): probe smaller
                # scales too, and any significant fall is an escape
                fell_small = False
                for sc in (1e-2, 1e-3):
                    fps = float(F(x + sc * t * v))
                    fms = float(F(x - sc * t * v))
                    if np.isfinite(fps) and np.isfinite(fms):
                        d2s = fps + fms - 2.0 * f0
                        floors = 64 * np.finfo(np.float64).eps * (
                            1.0 + abs(f0) + abs(fps) + abs(fms))
                        if d2s < -floors:
                            fell_small = True
                            break
                if d2 < -floor or d21 < -floor1 or fell_small:
                    return "saddle", (f"the gradient vanishes but this is not a {which}: the "
                                      "objective falls along the Hessian's softest direction "
                                      "-- try seeds 0..9 or an explicit start (start x: v0 on the strategy line)")
                if d2 > floor and d21 > floor1 and d2 < 1e3 * d21:
                    # second differences scale like t^2: true curvature, not a
                    # straight step out of a curved valley (which scales ~t^4)
                    if lmin > tol:
                        return "strict", (
                            f"a strict local {which}: the Hessian at the solution is positive "
                            "definite; global optimality is still not checked")
                    return "strict", (
                        f"a local {which}: the Hessian is badly conditioned "
                        f"(lambda_min/lambda_max ~ {ratio:.1g}), but the objective rises "
                        "along its softest direction; global optimality is still not checked")
                return "flat", (f"the Hessian at the solution is singular or nearly so along "
                                f"its softest direction, so the {which[:5]}izer is likely "
                                "not unique (a flat or curved valley of solutions) -- or the "
                                "curvature test is inconclusive")
        except Exception:
            pass
    return "flat", (f"the Hessian is badly conditioned (lambda_min/lambda_max ~ {ratio:.1g}); "
                    f"the {which[:5]}izer may not be unique")


# ---- the last check: look for a lower point -----------------------------------
#
# The last check before a solution is certified: look for a lower point.
#
# The gradient test, the curvature verdict and the cone search each prove a
# point optimal under assumptions (well-scaled tolerances, a nonzero curvature
# margin, constraints that are walls). When an assumption fails the certificate
# is wrong, and every one of those failures has one symptom: a feasible point
# right next to the answer with a lower objective. This module looks for one.
#
# A lower point counts only if the objective falls all along the straight
# line to it, so a neighbouring basin is not mistaken for a way down.
#
# It is a falsifier, not a prover: finding a lower point refutes the
# certificate; not finding one adds no new guarantee. It costs a few hundred
# objective evaluations, far less than the solve.

RADII = (1e-2, 1e-3, 1e-4, 1e-5)   # relative to the point's own size
RANDOM_DIRECTIONS = 16
MAX_AXES = 64                      # beyond this, sample axes instead of all
DENSE_MAX = 2000                   # unknowns: above this the directions are made
                                   # one at a time (see _lower_point_large)
DROP_REL = 1e-5                    # a drop under this share of the local
                                   # variation is solver precision, not a refutation
ROUNDING = 450                     # units of machine epsilon, relative to |f|: a
                                   # smaller drop is the objective's own rounding


def flat_tail(F, R, x, fx, viol_tol=1e-6):
    """Is a converged scalar unknown resting on a flat tail rather than at a
    minimum? (largest move, objective one decade out) if so, else None.

    The gradient test is local: an objective that descends forever toward
    an asymptote passes it wherever its slope drops under the tolerance.
    The missing fact is nonlocal, so look outward, at points up to one
    decade away. The unknown is unlocalized if the objective rises at none
    of them and moves by no more than 1e-3 (1 + |F|).

    Not rising is the test that matters. Every minimum rises beyond
    itself, however shallow it is or however small the objective's units;
    several unevenly spaced points keep a periodic objective from looking
    level. The inward side is no evidence either way: exp(-x) stopped at
    23 is far below its value at 2.3, and 23 is still not its minimizer.

    Where a constraint or a non-finite value excludes a point there is no
    claim. |x| < 1 is not probed: a decade can stay inside the bowl."""
    z = np.asarray(x, dtype=np.float64)
    if not abs(float(z.ravel()[0])) >= 1.0:
        return None
    move, v = 0.0, fx
    try:
        for k in (1.37, 2.6, 5.3, 10.0):
            p = jnp.asarray(z * k)
            if R is not None:
                eq, ineq = R(p)
                if float(max(jnp.max(jnp.abs(eq), initial=0.0),
                             jnp.max(ineq, initial=0.0))) > viol_tol:
                    return None
            v = float(F(p))
            if not np.isfinite(v) or v - fx > 1e-12 * (1.0 + abs(fx)):
                return None
            move = max(move, abs(v - fx))
    except Exception:
        return None                 # an unprobeable point earns no claim
    return (move, v) if move <= 1e-3 * (1.0 + abs(fx)) else None


def lower_point(f, residuals, x, *, hessian=None, seed=0, eps=np.finfo(np.float64).eps):
    """A feasible point near x with a clearly lower objective, or None.

    f(z) -> float, the objective in minimisation form.
    residuals(z) -> (eq, ineq), feasible when |eq| ~ 0 and ineq <= 0; None
    for an unconstrained problem.
    eps is the machine epsilon f is computed in. A float32 objective moves
    in steps of about 1e-7 |f|, so a drop of one such step refutes nothing.
    Returns (z, f(z), f(x)) when x is refuted.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    n = x.size
    if n == 0:
        return None
    fx = float(f(x))
    if not np.isfinite(fx):
        return None
    rng = np.random.default_rng(seed)

    # equalities: step inside their tangent space (exact for linear ones)
    null = None
    J_pinv = None
    if residuals is not None:
        eq0, in0 = (np.atleast_1d(np.asarray(r, dtype=np.float64)) for r in residuals(x))
        eq_slack = float(np.max(np.abs(eq0), initial=0.0))
        in_slack = float(np.max(in0, initial=0.0))
        if eq0.size:
            J = _jacobian_fd(lambda z: np.atleast_1d(np.asarray(residuals(z)[0], dtype=np.float64)), x)
            U, s, Vt = np.linalg.svd(J)
            rank = int(np.sum(s > 1e-10 * max(s[0], 1e-300)))
            null = Vt[rank:]
            if null.shape[0] == 0:
                return None             # the equalities pin the point down
            if rank > 0:
                J_pinv = Vt[:rank].T @ ((1.0 / s[:rank])[:, None] * U[:, :rank].T)

    def feasible(z):
        if residuals is None:
            return True
        eq, ineq = (np.atleast_1d(np.asarray(r, dtype=np.float64)) for r in residuals(z))
        tol = 1e-9 * (1.0 + float(np.max(np.abs(z))))
        return (float(np.max(np.abs(eq), initial=0.0)) <= eq_slack + tol
                and float(np.max(ineq, initial=0.0)) <= in_slack + tol)

    if null is None and n > DENSE_MAX:
        return _lower_point_large(f, feasible, x, fx, rng, seed, eps)

    # directions: the axes (they reach the faces of a box), the flattest
    # curvature directions (where inflections and saddles hide), and random ones
    dims = n if null is None else null.shape[0]
    axes = np.eye(dims)
    if dims > MAX_AXES:
        axes = axes[rng.choice(dims, MAX_AXES, replace=False)]
    dirs = [axes]
    if hessian is not None and null is None:
        H = np.asarray(hessian, dtype=np.float64).reshape(n, n)
        _, Q = np.linalg.eigh(0.5 * (H + H.T))
        dirs.append(Q.T[: min(4, n)])
    dirs.append(rng.normal(size=(RANDOM_DIRECTIONS, dims)))
    D = np.concatenate(dirs)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    if null is not None:
        D = D @ null
    D = np.concatenate([D, -D])

    base = max(float(np.max(np.abs(x))), 1.0)   # 1 in the units the program is written in
    vals, pts = [], []
    for r in RADII:
        for d in D:
            z = x + r * base * d
            if J_pinv is not None:
                for _ in range(3):
                    eq_z = np.atleast_1d(np.asarray(residuals(z)[0], dtype=np.float64))
                    z = z - J_pinv @ eq_z
            if feasible(z):
                fz = float(f(z))
                if np.isfinite(fz):
                    vals.append(fz)
                    pts.append(z)
    if not vals:
        return None
    vals = np.asarray(vals)
    spread = float(np.max(vals) - min(float(np.min(vals)), fx))
    # a lower point counts only if the objective keeps going down on the way
    # there: a probe that jumped a hill into the next basin refutes nothing. A
    # rise under a hundredth of the drop is no hill: next to a near-inflection
    # the minimum can be that shallow, and the point is not worth certifying
    for j in np.argsort(vals)[:20]:
        drop = fx - float(vals[j])
        if not (drop > DROP_REL * spread and drop > ROUNDING * eps * abs(fx)):
            break                       # sorted: no lower candidate is left
        z, slack = pts[j], 1e-2 * drop
        path = ([fx] + [float(f(x + t * (z - x)))
                        for t in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)] + [float(vals[j])])
        if all(b <= a + slack for a, b in zip(path, path[1:])):
            return z, float(vals[j]), fx
    return None

def _lower_point_large(f, feasible, x, fx, rng, seed, eps):
    """The same search for many unknowns: the same radii, MAX_AXES sampled
    axes and RANDOM_DIRECTIONS random directions, both ways along each, so
    the cost is the same few hundred evaluations at any size. Directions are
    made one at a time and candidate points are rebuilt, not kept, so memory
    stays at a few vectors."""
    n = x.size
    axes = rng.choice(n, MAX_AXES, replace=False)

    def direction(k):
        if k < MAX_AXES:
            d = np.zeros(n)
            d[axes[k]] = 1.0
            return d
        d = np.random.default_rng([seed, k]).normal(size=n)
        return d / np.linalg.norm(d)

    base = max(float(np.max(np.abs(x))), 1.0)
    count = MAX_AXES + RANDOM_DIRECTIONS

    def point(r, k, way):
        return x + way * r * base * direction(k)

    vals, where = [], []
    for r in RADII:
        for k in range(count):
            for way in (1.0, -1.0):
                z = point(r, k, way)
                if feasible(z):
                    fz = float(f(z))
                    if np.isfinite(fz):
                        vals.append(fz)
                        where.append((r, k, way))
    if not vals:
        return None
    vals = np.asarray(vals)
    spread = float(np.max(vals) - min(float(np.min(vals)), fx))
    for j in np.argsort(vals)[:20]:
        drop = fx - float(vals[j])
        if not (drop > DROP_REL * spread and drop > ROUNDING * eps * abs(fx)):
            break
        z, slack = point(*where[j]), 1e-3 * drop
        path = ([fx] + [float(f(x + t * (z - x)))
                        for t in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875)] + [float(vals[j])])
        if all(b <= a + slack for a, b in zip(path, path[1:])):
            return z, float(vals[j]), fx
    return None


def _jacobian_fd(g, x, h=1e-7):
    g0 = g(x)
    J = np.empty((g0.size, x.size))
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = h * (1.0 + abs(x[i]))
        J[:, i] = (g(x + e) - g(x - e)) / (2 * e[i])
    return J


def newton(f, x0, max_iter=100):
    """Damped Newton with backtracking; exact in one step on quadratics.
    Above 400 unknowns the step is matrix-free (CG on Hessian-vector products)."""
    fj, gj, Hj = jax.jit(f), jax.jit(jax.grad(f)), jax.jit(_dense_hessian(f))
    x = jnp.asarray(x0, dtype=jnp.float64)
    big = x.size > 400
    hvp = jax.jit(lambda z, v: jax.jvp(gj, (z,), (v,))[1]) if big else None
    Hconst = None
    if big:
        # a quadratic (constant Hessian) assembles H once, column by column,
        # and every step is an exact dense solve instead of CG
        try:
            key = jax.random.PRNGKey(0)
            vp = jax.random.normal(key, x.shape)
            a = hvp(x, vp)
            b2 = hvp(x + jax.random.normal(jax.random.fold_in(key, 1), x.shape), vp)
            scale = float(jnp.max(jnp.abs(a))) + 1e-12
            if bool(jnp.all(jnp.isfinite(a))) and bool(jnp.all(jnp.isfinite(b2))) \
                    and float(jnp.max(jnp.abs(a - b2))) <= 1e-9 * scale:
                Hconst = _hessian_blocks(gj, x)
        except Exception:
            Hconst = None
    fx = fj(x)
    reg, it, converged, gn = 0.0, 0, False, float("nan")
    for it in range(1, max_iter + 1):
        gx = gj(x)
        gn = float(jnp.linalg.norm(gx))
        if not np.isfinite(gn):
            break
        if grad_converged(gn, float(fx), 1e-9):
            converged = True
            break
        Hx = Hconst if Hconst is not None else (None if big else Hj(x))
        p, r = None, reg
        for _ in range(16):
            if Hx is None:
                cand, _ = jax.scipy.sparse.linalg.cg(
                    lambda v, rr=r: hvp(x, v) + rr * v, -gx, maxiter=int(x.size), tol=1e-12)
            else:
                cand = jnp.linalg.solve(Hx + r * jnp.eye(x.size), -gx)
            if bool(jnp.all(jnp.isfinite(cand))) and float(cand @ gx) < 0:
                p = cand
                break
            r = 1e-8 if r == 0 else 10 * r
        if p is None:
            p = -gx
        slope, t = float(p @ gx), 1.0
        while t > 1e-14:
            fn = fj(x + t * p)
            if np.isfinite(float(fn)) and float(fn) <= float(fx) + 1e-4 * t * slope:
                break
            t *= 0.5
        else:
            converged = grad_converged(gn, float(fx))
            break
        small = float(fx) - float(fn) <= 1e-15 * (1.0 + abs(float(fx)))
        x, fx = x + t * p, fn
        reg = r / 10 if r > 1e-8 else 0.0
        if small and t == 1.0:
            gn = float(jnp.linalg.norm(gj(x)))
            converged = grad_converged(gn, float(fx))
            break
    return x, {"method": "newton", "iterations": it, "converged": converged, "grad_norm": gn}


def lbfgs(f, x0, maxiter=5000, bounds=None):
    """L-BFGS-B (SciPy) on a compiled value-and-gradient; BFGS in pure JAX if SciPy is absent."""
    try:
        import scipy.optimize as so
    except ImportError:
        return bfgs(f, x0, maxiter)
    vg = jax.jit(jax.value_and_grad(f))

    def fg(z):
        v, g = vg(jnp.asarray(z))
        v = float(v)
        g = np.asarray(g, dtype=np.float64)
        if not np.isfinite(v) or not np.all(np.isfinite(g)):
            return np.inf, np.zeros_like(g)    # backtrack instead of accepting a cliff
        return v, g

    x0 = np.asarray(x0, dtype=np.float64)
    if bounds is not None:
        lo, hi = (np.asarray(b, dtype=np.float64) for b in bounds)
        x0 = np.clip(x0, lo, hi)
        bounds = list(zip(lo, hi))
    res = so.minimize(fg, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                      options={"maxiter": int(maxiter), "maxcor": 30, "gtol": 1e-10, "ftol": 1e-15})
    x = np.asarray(res.x, dtype=np.float64)
    fx, g = fg(x)
    if bounds is not None:                     # at an active bound, project the gradient
        g = x - np.clip(x - g, lo, hi)
    gn = float(np.linalg.norm(g))
    return jnp.asarray(res.x), {"method": "lbfgs", "iterations": int(res.nit),
                                "converged": grad_converged(gn, fx),
                                "grad_norm": gn}


def bfgs(f, x0, maxiter=5000):
    res = jax.scipy.optimize.minimize(f, jnp.asarray(x0, dtype=jnp.float64), method="BFGS",
                                      options={"maxiter": maxiter, "gtol": 1e-10})
    gn = float(jnp.linalg.norm(jax.grad(f)(res.x)))
    return res.x, {"method": "bfgs", "iterations": int(res.nit),
                   "converged": grad_converged(gn, float(res.fun)),
                   "grad_norm": gn}


def scheduled_lr(lr, t, wu, cosw, total):
    """Warmup then cosine decay; same expression as the interpreter, so runs match."""
    f = jnp.where(wu > 0, jnp.minimum(t / jnp.maximum(wu, 1.0), 1.0), 1.0)
    prog = jnp.maximum(t - wu, 0.0) / jnp.maximum(total - wu, 1.0)
    return lr * f * jnp.where(cosw > 0, 0.5 * (1.0 + jnp.cos(jnp.pi * prog)), 1.0)


def first_order(rule, f, x0, lr, steps, seed=0, warmup=0, decay=None, fm=None):
    """Adam or SGD (momentum 0.9) with a fresh step key each step: f(x, key).
    fm measures the final gradient (defaults to f on the full data)."""
    vg = jax.grad(f)
    b1, b2, eps = 0.9, 0.999, 1e-8
    base = jax.random.PRNGKey(seed)
    wu, cosw, total = float(warmup or 0), 1.0 if decay == "cosine" else 0.0, float(steps)

    def body(i, carry):
        x, m, v = carry
        t = i + 1
        gr = vg(x, jax.random.fold_in(base, t))
        tf = jnp.asarray(t, dtype=jnp.float64)
        lrt = scheduled_lr(lr, tf, wu, cosw, total)
        if rule == "sgd":
            m = 0.9 * m + gr
            return x - lrt * m, m, v
        m = b1 * m + (1 - b1) * gr
        v = b2 * v + (1 - b2) * gr * gr
        return x - lrt * (m / (1 - b1 ** tf)) / (jnp.sqrt(v / (1 - b2 ** tf)) + eps), m, v

    def loop(x):
        zeros = jnp.zeros_like(x)
        return jax.lax.fori_loop(0, int(steps), body, (x, zeros, zeros))[0]

    # donated: the loop works in this buffer, so it must be a copy
    x = jax.jit(loop, donate_argnums=0)(jnp.array(x0, dtype=jnp.float64, copy=True))
    gn = float(jnp.linalg.norm(jax.jit(jax.grad(fm or (lambda z: f(z, None))))(x)))
    return x, {"method": rule, "iterations": int(steps), "converged": None, "grad_norm": gn}


def diloco_first_order(inner_rule, f, x0, lr, steps, eta=0.7, mu=0.9, H=100, workers=2,
                       seed=0, warmup=0, decay=None, fm=None):
    """Compiled DiLoCo loop: K workers run H inner steps (persisting moments) per outer Nesterov step."""
    vg = jax.grad(f)
    b1, b2, eps = 0.9, 0.999, 1e-8
    base = jax.random.PRNGKey(seed)
    wu, cosw, total = float(warmup or 0), 1.0 if decay == "cosine" else 0.0, float(steps)
    K, H_int = max(1, int(workers)), max(1, int(H))
    eta_f, mu_f = float(eta), float(mu)

    @jax.jit
    def one_step(x, m, v, tf, w_base):
        gr = vg(x, jax.random.fold_in(w_base, jnp.asarray(tf, dtype=jnp.int32)))
        lrt = scheduled_lr(lr, tf, wu, cosw, total)
        if inner_rule == "sgd":
            m = 0.9 * m + gr
            return x - lrt * m, m, v
        m = b1 * m + (1 - b1) * gr
        v = b2 * v + (1 - b2) * gr * gr
        return x - lrt * (m / (1 - b1 ** tf)) / (jnp.sqrt(v / (1 - b2 ** tf)) + eps), m, v

    theta = jnp.array(x0, dtype=jnp.float64, copy=True)
    ms = [jnp.zeros_like(theta) for _ in range(K)]
    vs = [jnp.zeros_like(theta) for _ in range(K)]
    vel = jnp.zeros_like(theta)
    done = 0
    while done < int(steps):
        chunk = min(H_int, int(steps) - done)
        dsum = jnp.zeros_like(theta)
        for k in range(K):
            xk = jnp.array(theta, dtype=jnp.float64, copy=True)
            mk, vk = ms[k], vs[k]
            wb = base if k == 0 else jax.random.fold_in(base, k * 1000003)
            for s in range(1, chunk + 1):
                xk, mk, vk = one_step(xk, mk, vk, jnp.asarray(done + s, dtype=jnp.float64), wb)
            ms[k], vs[k] = mk, vk
            dsum = dsum + (theta - xk)
        davg = dsum / float(K)
        vel = mu_f * vel + davg
        theta = theta - eta_f * (mu_f * vel + davg)
        done += chunk
    gn = float(jnp.linalg.norm(jax.jit(jax.grad(fm or (lambda z: f(z, None))))(theta)))
    return theta, {"method": f"{inner_rule}>>diloco", "iterations": int(steps), "converged": None, "grad_norm": gn}


def rule_solve(step, nstate, f, x0, unravel, steps, seed=0, fm=None):
    """A first-order loop whose update is a compiled SEL step function, applied
    to every parameter tensor separately with `nstate` per-tensor state
    tensors (zeros to start); fresh step key each step: f(x, key)."""
    vg = jax.grad(f)
    base = jax.random.PRNGKey(seed)
    flat = lambda vs: jnp.concatenate([jnp.ravel(jnp.asarray(v, dtype=jnp.float64)) for v in vs])
    leaves = lambda s: jax.tree_util.tree_leaves(unravel(s))

    def body(i, carry):
        x, states = carry
        gr = vg(x, jax.random.fold_in(base, i + 1))
        xs, gs, sts = leaves(x), leaves(gr), [leaves(s) for s in states]
        nx, ns = [], [[] for _ in range(nstate)]
        for j, (xj, gj) in enumerate(zip(xs, gs)):
            out = step(xj, gj, *[s[j] for s in sts])
            out = out if isinstance(out, tuple) else (out,)
            nx.append(out[0])
            for k in range(nstate):
                ns[k].append(out[1 + k])
        return flat(nx), tuple(flat(s) for s in ns)

    def loop(x):
        zeros = jnp.zeros_like(x)
        return jax.lax.fori_loop(0, int(steps), body, (x, (zeros,) * nstate))[0]

    # donated: the loop works in this buffer, so it must be a copy
    x = jax.jit(loop, donate_argnums=0)(jnp.array(x0, dtype=jnp.float64, copy=True))
    gn = float(jnp.linalg.norm(jax.jit(jax.grad(fm or (lambda z: f(z, None))))(x)))
    return x, {"method": "rule", "iterations": int(steps), "converged": None, "grad_norm": gn}


def rule_unrolled(step, nstate, f, x0, steps, base, shape):
    """Inside a compiled loop: a fixed number of SEL step-rule updates (traceable)."""
    def body(t, carry):
        x, states = carry
        g = jax.grad(lambda z: f(z, jax.random.fold_in(base, t)))(x)
        out = step(x.reshape(shape), g.reshape(shape), *[s.reshape(shape) for s in states])
        out = out if isinstance(out, tuple) else (out,)
        return (jnp.ravel(jnp.asarray(out[0], dtype=jnp.float64)),
                tuple(jnp.ravel(jnp.asarray(o, dtype=jnp.float64)) for o in out[1:]))

    zeros = jnp.zeros_like(x0)
    x, _ = jax.lax.fori_loop(0, int(steps), body, (x0, tuple(zeros for _ in range(nstate))))
    return x


def unrolled(rule, f, x0, lr, steps, base):
    """Inside a compiled loop: a fixed number of Adam/SGD steps from x0 (traceable)."""
    b1, b2, eps = 0.9, 0.999, 1e-8

    def body(t, carry):
        x, m, v = carry
        g = jax.grad(lambda z: f(z, jax.random.fold_in(base, t)))(x)
        if rule == "sgd":
            m = 0.9 * m + g
            return x - lr * m, m, v
        m, v = b1 * m + (1 - b1) * g, b2 * v + (1 - b2) * g * g
        tt = t + 1.0
        return x - lr * (m / (1 - b1 ** tt)) / (jnp.sqrt(v / (1 - b2 ** tt)) + eps), m, v

    zeros = jnp.zeros_like(x0)
    x, _, _ = jax.lax.fori_loop(0, int(steps), body, (x0, zeros, zeros))
    return x


def solve(method, objective, params, *, args=(), seed=0, batch=None, sign=1.0, cx=None,
          warmup=0, decay=None, measure=None, bounds=None, eq=None, ineq=None, kinks=(),
          integrals=False):
    """Minimise sign * objective(params, cx) with the named method; returns (params, info).

    `seed` drives the solver's own step keys; the context `cx` carries the
    program's noise. `bounds` are simple box bounds for L-BFGS-B; `eq`/`ineq`
    are functions of (params, cx) whose residuals must vanish / stay <= 0:
    equalities alone solve by KKT, inequalities by augmented Lagrangian.

    info["converged"] is True only at a point that passed the gradient test and
    was shown not to be a saddle, False where a test failed, and None where the
    question is open: a fixed budget of random steps, or a saddle that could not
    be ruled out (info["note"] says why). `kinks` names what makes the objective
    not smooth; at a kink neither test means anything. info["caveats"] lists
    the reasons found to doubt the answer, as the interpreter's witness does."""
    cx = cx or Ctx(0)
    x0, unravel = ravel_pytree(params)
    objective, inner = _noting_inner(objective)
    mark = _LOOSE[0]
    params, info = _solve(method, objective, x0, unravel, args, seed, batch, sign, cx,
                          warmup, decay, measure, bounds, eq, ineq, kinks)
    # the solver ran inside a jit, where a subscript cannot raise: ask at the answer
    at = cx.measured(measure) if measure and method in ("adam", "sgd", "rule", "diloco") else cx
    all_within(mark, lambda: (objective(params, at), eq and eq(params, at), ineq and ineq(params, at)))
    # the objective was last measured at the answer: a nested solve that
    # stopped short of stationarity there makes that number a different
    # problem's, and the interpreter says so too
    short = [gn for gn, fz in inner[0] if not grad_converged(gn, fz)]
    if short:
        info["converged"] = False
        info["inner"] = ("a nested selection did not converge: gradient norm "
                         f"{max(short):.2e} at the answer")
    # same requadrature check as the interpreter: a fixed Gauss rule can be
    # gamed, so a deterministic solve whose objective holds an integral is
    # measured once more at twice the points
    fx = info.get("objective")
    if fx is None:
        try:
            fx = float(objective(params, at))
        except Exception:
            fx = float("nan")
    if (integrals and method not in ("adam", "sgd", "gda", "rule", "diloco")
            and np.isfinite(fx)):
        try:
            _QUAD_SCALE[0] = 2
            fx2 = float(objective(params, at))
        except Exception:
            fx2 = float("nan")
        finally:
            _QUAD_SCALE[0] = 1
        if not np.isfinite(fx2) or abs(fx2 - fx) > 1e-6 * (1.0 + abs(fx)):
            info["converged"] = False
            caveats = info.setdefault("caveats", [])
            if "under-resolved quadrature" not in caveats:
                caveats.append("under-resolved quadrature")
            if np.isfinite(fx2):
                extra = (f"the integral is under-resolved: the objective is {fx:.6g} with the "
                         f"current quadrature but {fx2:.6g} with twice the points -- raise it with "
                         "quad N in the strategy")
            else:
                extra = (f"the integral is under-resolved: the objective is {fx:.6g} with the "
                         "current quadrature but not even finite with twice the points -- the "
                         "iterate has structure between the quadrature nodes; raise quad N in "
                         "the strategy")
            note = info.get("note") or ""
            info["note"] = (note + "; " + extra) if note else extra
            info["requad"] = (fx, fx2)
    return params, info


def _noting_inner(objective):
    """The objective, and a box holding the nested solves of its latest
    concrete evaluation."""
    box = [[]]

    def noting(p, c):
        seen = []
        _INNER.append(seen)
        try:
            v = objective(p, c)
        finally:
            _INNER.pop()
        if not holds_trace(v):
            box[0] = seen
        return v

    return noting, box


def _solve(method, objective, x0, unravel, args, seed, batch, sign, cx,
           warmup, decay, measure, bounds, eq, ineq, kinks):

    def judged(run, f, second, residuals=None, where=" along the constraints", clip=None):
        """Solve, then look at the second order, as the interpreter does: a
        vanished gradient at a saddle is not convergence. Off a saddle there is
        a way down, so a constrained solve steps along it and goes on; an
        unconstrained one says where it stopped. Last, the objective itself is
        asked for a lower point next to this one: where the curvature is zero,
        only it can tell an inflection from a minimum.
        What could not be decided is not called converged."""
        x, info = run(x0)
        verdict, note, settled = None, "", False
        # a kinked objective misleads differencing, and so does float32
        able = not kinks and jax.config.jax_enable_x64
        for attempt in range(4):
            mult = info.pop("mult", None)
            info["objective"] = float(objective(unravel(x), cx))
            settled = bool(info.get("converged") and x.size and np.isfinite(info["objective"]))
            if not settled or not able:
                break
            try:
                verdict, note, v = second(f, x, mult, attempt)
            except Exception:
                verdict = v = None
            if verdict != "saddle" or v is None or attempt == 3:
                break
            step = 1e-2 * (1.0 + float(jnp.max(jnp.abs(x))))
            x2, info2 = run((clip or (lambda z: z))(jnp.asarray(x) + step * jnp.asarray(v)))
            info2["iterations"] += info["iterations"]
            if not float(f(x2)) < float(f(x)) or info2.get("violation", 0.0) > 1e-6:
                break                   # the way down led nowhere better
            x, info = x2, info2
        caveats = info["caveats"] = []
        if kinks:
            caveats.append("non-smooth objective under a gradient method")
        if not settled:
            return unravel(x), info
        if able:
            fv = jax.jit(f)
            rv = jax.jit(residuals) if residuals else None
            tail = flat_tail(fv, rv, x, float(fv(x))) if x.size == 1 else None
            if tail is not None and verdict == "far":
                verdict, note = "flat", ""      # it has no minimum to step to
            try:
                hit = lower_point(lambda z: float(fv(jnp.asarray(z))),
                                  (lambda z: rv(jnp.asarray(z))) if rv else None, np.asarray(x))
            except Exception:
                hit = None
            if hit is not None:
                # with curvature upward everywhere the tests passed on a
                # tolerance; with none, this is no minimum at any tolerance
                low = LOWER_NOTE.format(sign * hit[1], sign * hit[2])
                if verdict == "flat" and tail is None:
                    note, verdict = low, "saddle"
                else:
                    note = note + "; " + low if note else low
                caveats.append("a lower point nearby")
            if tail is not None:
                note = (note + "; " if note else "") + TAIL_NOTE.format(float(x.ravel()[0]))
                caveats.append("unlocalized")
        if verdict in ("saddle", "far"):
            info["converged"] = False
        elif verdict in (None, "searched"):
            info["converged"] = None
            if verdict is None:
                note = (KINK_NOTE.format(", ".join(kinks)) if kinks
                        else UNCHECKED_NOTE.format(where))
            if not kinks:
                caveats.append("saddle check skipped")
        info["note"] = note
        return unravel(x), info

    f = lambda x: sign * objective(unravel(x), cx)
    flat = lambda r: (lambda x: jnp.ravel(jnp.asarray(r(unravel(x), cx), dtype=jnp.float64)))
    none = lambda x: jnp.zeros(0)
    inner = "lbfgs" if method == "lbfgs" else "newton"
    if ineq is not None:
        req, rin = flat(eq) if eq is not None else None, flat(ineq)
        return judged(lambda z: solve_al(f, req, rin, z, inner=inner), f,
                      lambda f, x, mult, k: constrained_second_order(f, x, req, rin, mult=mult,
                                                                     attempt=k),
                      lambda z: ((req or none)(z), rin(z)))
    if eq is not None:
        ceq = flat(eq)

        def run(z):
            # descend first, as the interpreter does: Newton on the KKT system
            # alone lands on any stationary point -- a maximum or a saddle as
            # happily as the minimum (SEL-3)
            x, info = solve_al(f, ceq, None, z, inner=inner)
            # then a KKT polish from the feasible descent point, kept only if it
            # stays in the same basin (no objective increase)
            fx = float(f(x))
            xp, pinfo = solve_eq(f, ceq, x)
            if pinfo["converged"] and float(f(xp)) <= fx + 1e-9 * (1.0 + abs(fx)):
                pinfo["iterations"] += info["iterations"]
                pinfo["method"] = "al + kkt polish"
                return xp, pinfo
            return x, info

        return judged(run, f, lambda f, x, mult, k: constrained_second_order(
            f, x, ceq, mult=mult, attempt=k), lambda z: (ceq(z), none(z)))
    if bounds is not None:
        lo, hi = (jnp.asarray(b, dtype=jnp.float64) for b in bounds)
        return judged(lambda z: lbfgs(f, z, *(args or ()), bounds=bounds), f,
                      lambda f, x, mult, k: constrained_second_order(f, x, bounds=bounds, attempt=k),
                      lambda z: (none(z), jnp.concatenate([lo - z, z - hi])),
                      clip=lambda z: jnp.clip(z, lo, hi))
    if method in ("adam", "sgd"):
        lr = float(args[0]) if args else 1e-2
        steps = int(args[1]) if len(args) > 1 else 2000
        f = lambda x, key: sign * objective(unravel(x), cx if key is None else cx.stochastic(key, batch))
        cxm = cx.measured(measure)
        fm = lambda x: sign * objective(unravel(x), cxm)
        x, info = first_order(method, f, x0, lr, steps, seed, warmup, decay, fm)
        info["objective"] = float(objective(unravel(x), cxm))
        return unravel(x), info
    if method == "diloco":
        inner_rule = str(args[0]) if args else "adam"
        lr = float(args[1]) if len(args) > 1 else 1e-2
        steps = int(args[2]) if len(args) > 2 else 2000
        eta = float(args[3]) if len(args) > 3 else 0.7
        mu = float(args[4]) if len(args) > 4 else 0.9
        H = int(args[5]) if len(args) > 5 else 100
        workers = int(args[6]) if len(args) > 6 else 2
        f = lambda x, key: sign * objective(unravel(x), cx if key is None else cx.stochastic(key, batch))
        cxm = cx.measured(measure)
        fm = lambda x: sign * objective(unravel(x), cxm)
        x, info = diloco_first_order(inner_rule, f, x0, lr, steps, eta, mu, H, workers, seed, warmup, decay, fm)
        info["objective"] = float(objective(unravel(x), cxm))
        return unravel(x), info
    if method == "rule":
        step, steps, nstate = args[0], int(args[1]), int(args[2])
        f = lambda x, key: sign * objective(unravel(x), cx if key is None else cx.stochastic(key, batch))
        cxm = cx.measured(measure)
        fm = lambda x: sign * objective(unravel(x), cxm)
        x, info = rule_solve(step, nstate, f, x0, unravel, steps, seed, fm)
        info["objective"] = float(objective(unravel(x), cxm))
        return unravel(x), info
    solver = {"newton": newton, "lsq": newton, "lbfgs": lbfgs, "bfgs": bfgs}[method]
    # the interpreter and this code share second_order, so the verdicts cannot
    # drift; it gives no way down, so an unconstrained solve stops at a saddle
    kind = "argmax" if sign < 0 else "argmin"

    def second(f, x, mult, k):
        if x.size > SADDLE_DENSE_MAX:
            return (*second_order(f, x, kind), None)
        g, H = gradient_and_hessian(f, x)
        verdict, note = second_order(f, x, kind, H=H)
        if verdict == "strict":
            # an objective in small units passes the gradient test far from its
            # minimum: ask how far Newton would still go
            gap = float(np.linalg.norm(np.linalg.lstsq(H, g, rcond=None)[0]))
            gap /= 1.0 + float(np.linalg.norm(x))
            if gap > 1e-3:
                return "far", FAR_NOTE.format(gap), None
        return verdict, note, None

    return judged(lambda z: solver(f, z, *(int(a) for a in (args or ()))), f, second, where="")


# Before 0.8, JAX could not run a scan that stacks outputs under
# ensure_compile_time_eval ("Evaluation rule for 'empty' not implemented").
EAGER_SCAN_FAILS = tuple(int(k) for k in jax.__version__.split(".")[:2]) < (0, 8)


def outside_any_trace(compute):
    """compute(), concrete even when the caller is inside a jax.jit. On a JAX
    that cannot do that for a scan, the result may be the trace's tracer, and
    the caller must not keep it."""
    if EAGER_SCAN_FAILS:
        from jax._src.core import trace_state_clean     # private, but these releases are fixed
        if trace_state_clean():
            return compute()
    try:
        with jax.ensure_compile_time_eval():
            return compute()
    except NotImplementedError:
        if not EAGER_SCAN_FAILS:
            raise
        return compute()


def holds_trace(v) -> bool:
    return any(isinstance(x, jax.core.Tracer) for x in jax.tree_util.tree_leaves(v))


def cached(f):
    """A global value computed once (outside any trace)."""
    box = []

    def get():
        if not box:
            v = outside_any_trace(f)
            if EAGER_SCAN_FAILS and holds_trace(v):
                return v
            box.append(v)
        return box[0]

    return get


# ---- small helpers ---------------------------------------------------------------

def fn_(f, what):
    """f, about to be called."""
    if not callable(f):
        raise TypeError(f"{what} is not a function")
    return f


def app(f, x):
    """Juxtaposition when the kinds are only known at run time."""
    if f is jnp.log and isinstance(x, (Cat, Normal)):
        return lambda v: logdensity(x, v)
    if isinstance(f, (Cat, Normal)):
        return jnp.exp(logdensity(f, x))
    if callable(f):
        if callable(x):
            return compose(x, f)
        return f(*x) if isinstance(x, tuple) else f(x)
    if callable(x):          # p log p: a tensor juxtaposed with a function scales it
        return lambda *a: f * x(*a)
    return ap(f, x)


def top(v):
    return jnp.argmax(jnp.asarray(v), axis=-1)


def topk(v, k):
    """A 0/1 mask over the last axis marking the k largest entries."""
    v = jnp.asarray(v)
    _, idx = jax.lax.top_k(v, int(k))
    return jnp.sum(jax.nn.one_hot(idx, v.shape[-1], dtype=v.dtype), axis=-2)


def concat(*xs):
    return jnp.concatenate([jnp.atleast_1d(jnp.asarray(x)) for x in xs], axis=-1)


def same_range(name, where, *lengths):
    """Several tensors decide one index's range: they must agree, as the
    interpreter requires; min() would silently truncate the longer one."""
    ls = sorted({int(l) for l in lengths})
    if len(ls) > 1:
        raise ValueError(f"index '{name}' ranges over {ls[0]} in one place and "
                         f"{ls[-1]} in another in {where}")
    return ls[0]


def standard(x):
    x = jnp.asarray(x, dtype=jnp.float64)
    sd = jnp.std(x, axis=0)
    return (x - jnp.mean(x, axis=0)) / jnp.where(sd > 0, sd, 1.0)


def split(d, frac, part, seed=0):
    n = d.n if isinstance(d, Data) else int(np.shape(d)[0])
    cut = int(round(float(frac) * n))
    if isinstance(d, Windows):
        # contiguous, with the straddling windows dropped, so no test target
        # ever appears in a training window (SEL-7); each part is again a
        # window set, so splitting it again stays contiguous (SEL-18)
        raw = d._raw if d.paged else d.tokens
        if raw is None:
            raise ValueError("cannot split a virtual paged Windows without a backing token stream")
        toks = raw[:cut] if part == "train" else raw[cut:]
        if len(toks) > d.width:
            return Windows(toks, d.width, page_step=d.page_step)
        idx = np.arange(0, max(cut - d.width, 0), dtype=np.int64) if part == "train" else np.arange(cut, n, dtype=np.int64)
        return Data(*d.take(idx if d.paged else jnp.asarray(idx)))
    order = np.random.default_rng(seed).permutation(n)
    idx = order[:cut] if part == "train" else order[cut:]
    if isinstance(d, Data):
        return Data(*d.take(jnp.asarray(idx)))
    return jnp.asarray(np.asarray(d)[idx])


# ---- loaders (paths relative to base_dir) ------------------------------------------

def _encode_char_text(raw: str):
    vocab = sorted(set(raw))
    index = {t: i for i, t in enumerate(vocab)}
    dt = np.uint8 if (len(raw) >= _LARGE_CHAR_STREAM and len(vocab) <= 256) else np.int32
    if raw and all(ord(c) < 256 for c in vocab):
        lut = np.zeros(256, dtype=dt)
        for c, i in index.items():
            lut[ord(c)] = i
        ids = np.empty(len(raw), dtype=dt)
        step = 1 << 24
        for pos in range(0, len(raw), step):
            chunk = raw[pos : pos + step]
            ids[pos : pos + len(chunk)] = lut[np.frombuffer(chunk.encode("latin-1"), dtype=np.uint8)]
        return vocab, index, ids
    return vocab, index, np.fromiter((index[c] for c in raw), dtype=dt, count=len(raw))


def _stream_char_file(path):
    vocab_set = set()
    total = 0
    step = 1 << 24
    with open(path, encoding="utf-8") as fh:
        while True:
            chunk = fh.read(step)
            if not chunk:
                break
            vocab_set.update(chunk)
            total += len(chunk)
    vocab = sorted(vocab_set)
    index = {t: i for i, t in enumerate(vocab)}
    dt = np.uint8 if len(vocab) <= 256 else np.int32
    lut = None
    if all(ord(c) < 256 for c in vocab):
        lut = np.zeros(256, dtype=dt)
        for c, i in index.items():
            lut[ord(c)] = i
    ids = np.empty(total, dtype=dt)
    pos = 0
    with open(path, encoding="utf-8") as fh:
        while True:
            chunk = fh.read(step)
            if not chunk:
                break
            m = len(chunk)
            if lut is not None:
                ids[pos : pos + m] = lut[np.frombuffer(chunk.encode("latin-1"), dtype=np.uint8)]
            else:
                ids[pos : pos + m] = np.fromiter((index[c] for c in chunk), dtype=dt, count=m)
            pos += m
    return vocab, index, ids


class Corpus:
    def __init__(self, tokens, level, *, _precomputed=None):
        self.level = level
        if _precomputed is not None:
            self.vocab, self.index, self.ids = _precomputed
        elif level == "char" and isinstance(tokens, str):
            self.vocab, self.index, self.ids = _encode_char_text(tokens)
        else:
            self.vocab = sorted(set(tokens))
            self.index = {t: i for i, t in enumerate(self.vocab)}
            self.ids = np.array([self.index[t] for t in tokens], dtype=np.int32)


def read_text(path, level="char"):
    import re
    if level == "char" and os.path.getsize(path) >= _LARGE_CHAR_STREAM:
        return Corpus(None, "char", _precomputed=_stream_char_file(path))
    with open(path, encoding="utf-8") as fh:
        raw = fh.read()
    return Corpus(raw if level == "char" else re.findall(r"\w+|[^\w\s]", raw), level)


CORPORA = {"tinyshakespeare": (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
    "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"),
    "tinystories": (
    "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/"
    "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64/TinyStoriesV2-GPT4-valid.txt",
    "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d")}


def read_corpus(name, level="char"):
    """A standard corpus, downloaded once to $SEL_CACHE (default ~/.cache/sel) and checked."""
    import hashlib
    import urllib.request
    from pathlib import Path
    url, digest = CORPORA[name]
    path = Path(os.environ.get("SEL_CACHE", Path.home() / ".cache" / "sel")) / f"{name}.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=60) as r:
            raw = r.read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise RuntimeError(f"checksum mismatch for {name}")
        path.write_bytes(raw)
    return read_text(path, level)


def read_npz(path, key=None):
    with np.load(path) as z:
        return z[key] if key is not None else z[z.files[0]]


def read_csv(path):
    import csv
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))[1:]
    cols = list(zip(*rows))
    out = []
    for col in cols:
        try:
            out.append(np.array([float(v) for v in col]))
        except ValueError:
            cats = sorted(set(col))
            out.append(np.array([float(cats.index(v)) for v in col]))
    return np.stack(out, axis=1)


def read_images(path, size=None, mode=None):
    from pathlib import Path
    from PIL import Image
    root = Path(path)
    subdirs = sorted(d for d in root.iterdir() if d.is_dir())
    groups = list(enumerate(subdirs)) if subdirs else [(0, root)]
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
    files = [(lab, f) for lab, d in groups for f in sorted(d.iterdir()) if f.suffix.lower() in exts]
    imgs = [Image.open(f) for _, f in files]
    if mode is None:
        mode = "gray" if all(im.mode in ("L", "1", "I", "I;16") for im in imgs) else "rgb"
    size = imgs[0].size if size is None else ((int(size), int(size)) if np.ndim(size) == 0 else tuple(size))
    out = []
    for im in imgs:
        im = im.convert("L" if mode == "gray" else "RGB")
        if im.size != tuple(size):
            im = im.resize(tuple(size), Image.BILINEAR)
        out.append(np.asarray(im, dtype=np.float64) / 255.0)
    return Data(np.stack(out), np.array([lab for lab, _ in files], dtype=np.int32))
