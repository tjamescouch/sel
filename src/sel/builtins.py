"""Built-in functions available to every program."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from .values import (Builtin, DataSet, DrawFn, Env, MappedFn, Normal, NormalFamily, PartialFn,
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


FUNCTIONS = {
    # elementwise
    "relu": jax.nn.relu, "tanh": jnp.tanh, "exp": jnp.exp, "log": jnp.log,
    "sqrt": jnp.sqrt, "sigmoid": jax.nn.sigmoid, "softplus": jax.nn.softplus,
    "abs": jnp.abs, "sin": jnp.sin, "cos": jnp.cos, "sign": jnp.sign,
    "min": jnp.minimum, "max": jnp.maximum, "clip": jnp.clip,
    # reductions and friends
    "sum": jnp.sum, "prod": jnp.prod, "mean": jnp.mean, "std": jnp.std, "var": jnp.var,
    "softmax": jax.nn.softmax,
    "logsumexp": jax.scipy.special.logsumexp, "H": _entropy,
    # learning
    "xent": _xent, "norm": _layer_norm,
    "top": lambda v: jnp.argmax(jnp.asarray(v), axis=-1),
    # construction
    "logspace": lambda a, b, n: jnp.logspace(a, b, int(n)),
    "linspace": lambda a, b, n: jnp.linspace(a, b, int(n)),
    "zeros": lambda *shape: jnp.zeros(tuple(int(s) for s in shape)),
    "ones": lambda *shape: jnp.ones(tuple(int(s) for s in shape)),
    "data": DataSet,
    # partial derivatives of two-variable functions: dx(u)(x, y), dy(dy(u))(x, y)
    "dx": lambda f: PartialFn(f, 0),
    "dy": lambda f: PartialFn(f, 1),
    # lift a single-vector function over a sequence axis: map(lin(n, m)) xs
    "map": lambda f: MappedFn(f),
}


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
