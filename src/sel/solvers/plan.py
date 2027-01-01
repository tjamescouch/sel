"""Strategies: the via line becomes a Plan, bound to its top-level definition."""
from __future__ import annotations
from dataclasses import dataclass, field
import jax
import jax.numpy as jnp
import jax.scipy.optimize
import jax.scipy.sparse.linalg
import numpy as np
from jax.flatten_util import ravel_pytree
from .. import nodes as N
from .._prelude import curvature_verdict  # single-sourced: the compiler inlines the same code
from ..evaluator import Let, group_defs, poison, push_where, src, walk
from ..values import (PRECISION, UNKNOWN, ChebConst, ChebFn, ChebNFn, Closure, Fn, Range, SelError,
                     Selection, Slot, SlotRef, Thunk, Uninit, Witness)

GRADIENT_METHODS = {"newton", "lbfgs", "adam", "sgd", "lsq", "gda", "rule", "diloco"}
STOCHASTIC = {"adam", "sgd", "gda", "rule", "diloco"}   # fresh noise (and minibatches) every step
FREE_METHODS = {"grid", "nelder"}
ROOT_METHODS = {"root"}                     # equations only: Gauss-Newton on the residual
EIGEN_METHODS = {"eigen"}                   # dense generalized eigensolve
SADDLE_METHODS = {"eg"}                     # extragradient: min-max games only
SELECTING = {"argmin", "argmax"}
OPTIONS = ("batch", "seeds", "disc", "samples", "iterations", "steps", "start",
           "warmup", "decay", "measure", "quad", "workers")     # what may follow the solver on a via line


# ---------------------------------------------------------------- strategies

@dataclass
class Plan:
    method: str | None = None
    args: list = field(default_factory=list)
    disc: dict = field(default_factory=dict)
    seeds: list | None = None
    samples: int | None = None
    batch: int | None = None
    iterations: int | None = None
    lr: float | None = None
    text: str | None = None
    warmup: int | None = None       # linear learning-rate warmup steps (adam, sgd)
    decay: str | None = None        # "cosine": decay the learning rate to 0 after warmup
    measure: int | None = None      # stochastic witnesses measure on N sampled rows
    quad: int | None = None         # Gauss-Legendre points per integral axis
    start: dict = field(default_factory=dict)   # explicit starting values by variable name
    start_ast: dict = field(default_factory=dict)  # the unevaluated start expressions, for
                                                   # the compiler: a start can read data, and
                                                   # baking its example value breaks reuse
    steps: int | None = None        # step count for via rule(step)
    workers: int | None = None      # worker count K for via adam(...) >> diloco(eta, mu, H) workers K
    stages: list | None = None      # chained solvers (via lbfgs(100) >> newton): [(method, args)]


_ANY_ORIGIN = object()     # trusted by-name lookups (top-level solves, the compiler)


def _plan_env(ev):
    """Strategy options evaluate in the user-facing scope: globals plus any
    published solutions, so `start x: y` can read an earlier stage."""
    return getattr(ev.prog, "scope", ev.prog.globals)


def strategy_plan(ev, label: str, via, origin=_ANY_ORIGIN) -> Plan:
    from ..parser import parse

    plan = Plan()
    stmt = None
    # a strategy names its selection, but the NAME is not the identity: a local
    # where-def that happens to be called 'fit' must not pick up the top-level
    # fit's via line (or its sidecar entry). Callers that hold the selection
    # pass its origin; it must be the definition the program binds to that name.
    shadowed = (origin is not _ANY_ORIGIN
                and getattr(ev.prog, "def_origin", {}).get(label) is not origin)
    if via is None and not shadowed:
        # the sidecar config names strategies by selection, and it must hold
        # wherever the selection is solved -- a dependent definition, a sweep,
        # a refine -- not only inside Program.run (SEL-4, SEL-9)
        cfg = getattr(ev.prog, "config", None) or {}
        via = cfg.get("via", {}).get(label)
    if via is not None:
        try:
            (stmt,) = parse(f"{label or 'it'} via {via}")
        except Exception as err:
            raise SelError(f"cannot read strategy '{via}': {err}") from None
    elif not shadowed:
        lines = ev.prog.strategies.get(label)
        if lines:
            stmt = lines[0]
    if stmt is None:
        return plan

    plan.text = src(stmt.solver)

    def one(solver):
        if isinstance(solver, N.Name):
            method, args = solver.id, []
        elif isinstance(solver, N.Call) and isinstance(solver.fn, N.Name):
            method = solver.fn.id
            args = [ev.value(ev.eval(a, _plan_env(ev))) for a in solver.args]
        else:
            raise SelError(f"unknown solver {src(solver)}")
        if method == "extragradient":
            method = "eg"
        if method not in GRADIENT_METHODS | FREE_METHODS | SADDLE_METHODS | EIGEN_METHODS | ROOT_METHODS:
            raise SelError(f"unknown solver '{method}'; available: "
                           + ", ".join(sorted(GRADIENT_METHODS | FREE_METHODS | EIGEN_METHODS | ROOT_METHODS
                                              | {"extragradient"})))
        max_args = {"adam": 2, "sgd": 2, "gda": 2, "eg": 2, "newton": 1, "lsq": 1, "lbfgs": 1,
                    "grid": 1, "nelder": 0, "rule": 1, "eigen": 0, "root": 1, "diloco": 3}[method]
        if len(args) > max_args:
            what = ("the step function" if method == "rule"
                    else "(eta, mu, H)" if method == "diloco"
                    else "its iteration count" if max_args == 1
                    else "none" if max_args == 0 else "(lr, steps)")
            raise SelError(f"{method} takes at most {max_args} argument(s) ({what}); "
                           f"learning rates belong to the stochastic solvers: via adam(lr, steps)")
        return method, args

    def _unpack_diloco_args(d_args):
        if len(d_args) == 0:
            eta, mu, H = 0.7, 0.9, 100
        elif len(d_args) == 1:
            eta, mu, H = 0.7, 0.9, int(d_args[0])
        elif len(d_args) == 2:
            eta, mu, H = float(d_args[0]), float(d_args[1]), 100
        else:
            eta, mu, H = float(d_args[0]), float(d_args[1]), int(d_args[2])
        if H < 1:
            raise SelError(f"diloco inner step interval H must be >= 1, got {H}")
        return eta, mu, H

    def flatten(sv):
        if isinstance(sv, N.BinOp) and sv.op == ">>":
            return flatten(sv.left) + flatten(sv.right)
        return [sv]

    chain = flatten(stmt.solver)
    if len(chain) > 1:
        # via lbfgs(100) >> newton or via adam(lr, steps) >> diloco(eta, mu, H)
        raw_stages = [one(sv) for sv in chain]
        for m, _ in raw_stages:
            if m not in {"adam", "sgd", "newton", "lbfgs", "lsq", "diloco"}:
                raise SelError(f"'{m}' cannot be chained with >>; chain stages come from "
                               "adam, sgd, diloco, lbfgs, newton (and lsq)")
        folded = []
        for m, a in raw_stages:
            m = "newton" if m == "lsq" else m
            if m == "diloco":
                if not folded or folded[-1][0] not in ("adam", "sgd"):
                    raise SelError("diloco wraps a preceding stochastic solver: "
                                   "write via adam(lr, steps) >> diloco(eta, mu, H)")
                im, ia = folded.pop()
                ilr = float(ia[0]) if ia else 1e-2
                isteps = int(ia[1]) if len(ia) > 1 else 2000
                eta, mu, H = _unpack_diloco_args(a)
                folded.append(("diloco", [im, ilr, isteps, eta, mu, H]))
            else:
                folded.append((m, a))
        plan.stages = folded
        plan.method, plan.args = plan.stages[-1]
    else:
        plan.method, plan.args = one(stmt.solver)
        if plan.method == "diloco":
            raise SelError("diloco wraps a preceding stochastic solver: "
                           "write via adam(lr, steps) >> diloco(eta, mu, H)")

    for opt in stmt.options:
        if opt.key == "disc":
            v = opt.value
            if not (isinstance(v, N.Call) and isinstance(v.fn, N.Name)):
                raise SelError(f"disc needs a basis such as cheb(32), got {src(v)}")
            plan.disc[opt.target] = (v.fn.id, [ev.value(ev.eval(a, _plan_env(ev))) for a in v.args])
        elif opt.key == "seeds":
            v = ev.eval(opt.value, _plan_env(ev))
            if isinstance(v, Range):
                plan.seeds = list(range(int(v.lo), int(v.hi) + 1))
            else:
                plan.seeds = list(range(int(ev.value(v))))
        elif opt.key == "iterations":
            plan.iterations = int(ev.value(ev.eval(opt.value, _plan_env(ev))))
        elif opt.key == "batch":
            plan.batch = int(ev.value(ev.eval(opt.value, _plan_env(ev))))
        elif opt.key == "samples":
            plan.samples = _whole_at_least(ev, opt, "samples", 1)
        elif opt.key == "warmup":
            plan.warmup = int(ev.value(ev.eval(opt.value, _plan_env(ev))))
        elif opt.key == "decay":
            if not (isinstance(opt.value, N.Name) and opt.value.id == "cosine"):
                raise SelError(f"unknown decay '{src(opt.value)}'; only 'decay cosine' is supported")
            plan.decay = "cosine"
        elif opt.key == "measure":
            plan.measure = int(ev.value(ev.eval(opt.value, _plan_env(ev))))
        elif opt.key == "quad":
            plan.quad = _whole_at_least(ev, opt, "quad", 1)
        elif opt.key == "start":
            # start x0 (one variable) or start a: a0, named per variable
            plan.start[opt.target or ""] = ev.value(ev.eval(opt.value, _plan_env(ev)))
            plan.start_ast[opt.target or ""] = opt.value
        elif opt.key == "steps":
            plan.steps = int(ev.value(ev.eval(opt.value, _plan_env(ev))))
        elif opt.key == "workers":
            w = int(ev.value(ev.eval(opt.value, _plan_env(ev))))
            if w < 1:
                raise SelError(f"workers must be >= 1, got {w}")
            plan.workers = w
        elif opt.key == "inner":
            raise SelError(f"'{label}': the option 'inner {opt.target or src(opt.value)}' is not "
                           "supported; name the inner selection and give it its own via line")
        else:
            raise SelError(f"unknown strategy option '{opt.key}'; available: "
                           + ", ".join(sorted(OPTIONS)))
    if plan.steps is not None and plan.method != "rule":
        raise SelError("'steps' sets the step count of a step rule (via rule(step) steps 500); "
                       "adam and sgd take it as their second argument (via adam(lr, steps)), "
                       "and newton and lbfgs as their only one (via newton(80))")
    return plan


def _whole_at_least(ev, opt, name: str, least: int) -> int:
    """A strategy count such as `quad 32` or `samples 64`: a whole number, at least `least`."""
    raw = ev.value(ev.eval(opt.value, _plan_env(ev)))
    try:
        v = float(np.asarray(raw))
    except (TypeError, ValueError):
        raise SelError(f"{name} must be a whole number >= {least}, got {raw!r}") from None
    if not np.isfinite(v) or v != int(v) or int(v) < least:
        raise SelError(f"{name} must be a whole number >= {least}, got {raw}")
    return int(v)


def describe(method: str, plan: Plan) -> str:
    if plan.text and plan.method == method:
        return plan.text
    return method + (" (default)" if plan.method is None else "")
