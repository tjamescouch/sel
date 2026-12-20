"""User step rules (via rule(step))."""
from __future__ import annotations
from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.optimize
import jax.scipy.sparse.linalg
import numpy as np
import scipy.optimize as so
from jax.flatten_util import ravel_pytree
from .. import nodes as N
from .._prelude import curvature_verdict  # single-sourced: the compiler inlines the same code
from ..evaluator import Let, group_defs, poison, push_where, src, walk
from ..values import (PRECISION, UNKNOWN, ChebConst, ChebFn, ChebNFn, Closure, Fn, Range, SelError,
                     Selection, Slot, SlotRef, Thunk, Uninit, Witness)
from .methods import grad_converged, maybe_jit


# ---------------------------------------------------------------- step rules (via rule(step))

def rule_arity(step_fn, label: str) -> int:
    """How many state tensors a step rule carries: its arity minus (x, g)."""
    params = getattr(step_fn, "params", None)
    if not isinstance(step_fn, Fn) or params is None:
        raise SelError(f"'{label}': rule(step) takes a SEL function from (x, g, state...) to "
                       f"(x', state'...), e.g.  step(W, g, m) = (W - lr (mu m + g), mu m + g)")
    if len(params) < 2:
        raise SelError(f"'{label}': a step rule takes at least (x, g); "
                       f"'{getattr(step_fn, 'name', 'step')}' takes {len(params)} argument(s)")
    return len(params) - 2


def rule_apply(ev, step_fn, nstate: int, label: str, xs, gs, states):
    """One update of a step rule, applied to every decision tensor separately.

    xs, gs: lists of tensors in decision order; states: a tuple (one entry per
    state slot) of such lists. Returns (new xs, new states), same structure.
    Each state tensor keeps its parameter's shape, so the whole loop stays one
    flat carry under jit/scan."""
    name = getattr(step_fn, "name", "step")
    new_x, new_s = [], [[] for _ in range(nstate)]
    for i, (xi, gi) in enumerate(zip(xs, gs)):
        si = tuple(s[i] for s in states)
        with ev.mode(tracing=True):
            out = ev.value(step_fn.call(ev, (xi, gi) + si))
        out = out if isinstance(out, tuple) else (out,)
        if len(out) != 1 + nstate:
            raise SelError(f"'{label}': '{name}' takes {nstate} state tensor(s), so it must "
                           f"return {1 + nstate} value(s) (x', state'...); it returned {len(out)}")
        vals = []
        for k, o in enumerate(out):
            o = jnp.asarray(ev.value(o), dtype=jnp.float64)
            if o.shape != jnp.shape(jnp.asarray(xi)):
                what = "x'" if k == 0 else f"its state {k}"
                raise SelError(f"'{label}': '{name}' returned {what} with shape {tuple(o.shape)} "
                               f"for a tensor of shape {tuple(jnp.shape(jnp.asarray(xi)))}; the "
                               "rule is applied per decision tensor, and each state keeps its "
                               "tensor's shape")
            vals.append(o)
        new_x.append(vals[0])
        for k in range(nstate):
            new_s[k].append(vals[1 + k])
    return new_x, tuple(new_s)


def make_rule_solver(ev, step_fn, unravel, label: str):
    """A first-order solver whose update is a SEL function (via rule(step) steps N).

    The runtime keeps everything else: the gradient of the (possibly
    minibatched) objective, fresh noise per step, the augmented Lagrangian for
    constraints, and the witness. Matches constrained()'s inner-solver
    interface (fun, x0, steps, params, compiled, keyed, seed, ...)."""
    nstate = rule_arity(step_fn, label)

    def prepare(fun, keyed: bool = False):
        vg = jax.value_and_grad(fun)

        # each step works in the buffers of the last: x and states are gone
        @partial(jax.jit, donate_argnums=(0, 1))
        def step(x, states, key, *params):
            args = ((key,) if keyed else ()) + params
            _, gr = vg(x, *args)
            nx, ns = rule_apply(ev, step_fn, nstate, label,
                                unravel(x), unravel(gr), tuple(unravel(s) for s in states))
            flat = lambda leaves: jnp.concatenate([jnp.ravel(v) for v in leaves])
            return flat(nx), tuple(flat(s) for s in ns)
        return step

    def solver(fun, x0, steps: int = 2000, params=(), compiled=None, keyed: bool = False,
               seed: int = 0, warmup=None, decay=None):
        step = compiled or prepare(fun, keyed)
        x = jnp.array(x0, dtype=jnp.float64, copy=True)     # the step consumes it
        states = tuple(jnp.zeros_like(x) for _ in range(nstate))
        base = jax.random.PRNGKey(seed)
        for t in range(1, int(steps) + 1):
            x, states = step(x, states, jax.random.fold_in(base, t), *params)
        del states      # room for the gradient below
        if keyed:       # the caller measures the full-batch gradient
            return x, {"iterations": int(steps), "converged": False, "grad_norm": None}
        fx, gr = maybe_jit(jax.value_and_grad(fun))(x, *params)
        gn = float(jnp.linalg.norm(gr))
        return x, {"iterations": int(steps), "converged": grad_converged(gn, float(fx), PRECISION.loose_tol),
                   "grad_norm": gn}

    solver.prepare = prepare
    return solver
