"""Built-in functions available to every program."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .values import (Builtin, DataSet, DrawFn, Env, MappedFn, Normal, NormalFamily,
                     PathBuiltin, SelError, UniformFamily)


def _kl(p, q):
    """KL(p || q) for normal distributions (closed form, summed over dimensions)."""
    if not (isinstance(p, Normal) and isinstance(q, Normal)):
        raise SelError("KL is implemented for normal distributions")
    mp, sp = jnp.asarray(p.mu), jnp.asarray(p.sigma)
    mq, sq = jnp.asarray(q.mu), jnp.asarray(q.sigma)
    shape = jnp.broadcast_shapes(mp.shape, sp.shape, mq.shape, sq.shape)
    kl = jnp.log(sq / sp) + (sp ** 2 + (mp - mq) ** 2) / (2 * sq ** 2) - 0.5
    return jnp.sum(jnp.broadcast_to(kl, shape))


def _layer_norm(x):
    x = jnp.asarray(x)
    mu = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.var(x, axis=-1, keepdims=True)
    return (x - mu) / jnp.sqrt(var + 1e-5)


def _xent(logits, label):
    return -jax.nn.log_softmax(jnp.asarray(logits))[jnp.asarray(label).astype(jnp.int32)]


def _entropy(p):
    p = jnp.asarray(p)
    return -jnp.sum(jnp.where(p > 0, p * jnp.log(jnp.where(p > 0, p, 1.0)), 0.0))


def _topk(v, k):
    """A 0/1 mask over the last axis marking the k largest entries of v."""
    v = jnp.asarray(v)
    k = int(k)
    if not 1 <= k <= v.shape[-1]:
        raise SelError(f"topk(v, k): k must be between 1 and {v.shape[-1]} (the last axis), got {k}")
    _, idx = jax.lax.top_k(v, k)
    return jnp.sum(jax.nn.one_hot(idx, v.shape[-1], dtype=v.dtype), axis=-2)


def _concat(*xs):
    if len(xs) < 2:
        raise SelError("concat(a, b, ...) takes at least two tensors")
    return jnp.concatenate([jnp.atleast_1d(jnp.asarray(x)) for x in xs], axis=-1)


FUNCTIONS = {
    # elementwise
    "relu": jax.nn.relu, "tanh": jnp.tanh, "exp": jnp.exp, "log": jnp.log,
    "sqrt": jnp.sqrt, "sigmoid": jax.nn.sigmoid, "softplus": jax.nn.softplus,
    "abs": jnp.abs, "sin": jnp.sin, "cos": jnp.cos, "sign": jnp.sign,
    "min": jnp.minimum, "max": jnp.maximum, "clip": jnp.clip,
    # sg(x) is x with no gradient: regress onto a target built from the model
    # itself and held fixed (MeanFlow, consistency and EMA targets, detach)
    "sg": jax.lax.stop_gradient,
    # select(cond, a, b) is jnp.where: unlike mask arithmetic (c*a + (1-c)*b),
    # a NaN or inf in the unchosen branch never reaches the value
    "select": lambda c, a, b: jnp.where(c, a, b),
    # reductions and friends
    "sum": jnp.sum, "prod": jnp.prod, "mean": jnp.mean, "std": jnp.std, "var": jnp.var,
    "softmax": jax.nn.softmax,
    "logsumexp": jax.scipy.special.logsumexp, "H": _entropy,
    # learning
    "xent": _xent, "norm": _layer_norm,
    "top": lambda v: jnp.argmax(jnp.asarray(v), axis=-1),
    # tensor shuffling: block-sparse attention, ranking, input assembly
    # (transpose is not a builtin: it is a SEL definition in prelude.sel)
    "topk": _topk, "sort": lambda v: jnp.sort(jnp.asarray(v), axis=-1),
    "concat": _concat,
    # construction
    "logspace": lambda a, b, n: jnp.logspace(a, b, int(n)),
    "linspace": lambda a, b, n: jnp.linspace(a, b, int(n)),
    "zeros": lambda *shape: jnp.zeros(tuple(int(s) for s in shape)),
    "ones": lambda *shape: jnp.ones(tuple(int(s) for s in shape)),
    "data": DataSet,
    # lift a single-vector function over a sequence axis: map(lin(n, m)) xs
    "map": lambda f: MappedFn(f),
}
# dx, dy, lap and friends are not built in: they are SEL definitions in
# prelude.sel, written with the gradient binder ('[x] f(x, y)).


def make_builtins() -> Env:
    env = Env({name: Builtin(name, fn) for name, fn in FUNCTIONS.items()})
    env.vars["inf"] = jnp.inf
    env.vars["pi"] = 3.141592653589793      # shadowed by any program definition of pi
    from . import data
    for name, fn in data.FUNCTIONS.items():
        env.vars[name] = Builtin(name, fn)
    for name, fn in data.PATH_LOADERS.items():
        env.vars[name] = PathBuiltin(name, fn)
    env.vars["draw"] = DrawFn()
    env.vars["N"] = NormalFamily()
    env.vars["U"] = UniformFamily()
    env.vars["KL"] = Builtin("KL", lambda p, q: _kl(p, q if not isinstance(q, NormalFamily)
                                                     else Normal(0.0, 1.0)), raw=False)
    return env
