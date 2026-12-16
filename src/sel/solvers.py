"""Solving selections: decision variables, strategies, solvers, witnesses.

A selection is solved in five steps:

1. Collect decision variables: inline `?x` parameters, binder variables
   (`@[w]`, `@[mu: [k, d]]`, `@[l >= 0]`, `@[u: R -> R]`), modules named in a
   binder (`@[net]`), and for a bare `@` every module parameter the objective
   touches.
2. Discover their shapes by evaluating the objective (see evaluator.py).
3. Flatten them into one vector x and build f(x) and the constraint residuals.
4. Pick a solver: the strategy file's choice if there is one, otherwise a
   default by problem structure.
5. Write the solution back into the store and return a Witness that records
   how it was found and how good the evidence is.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import jax.scipy.optimize
import jax.scipy.sparse.linalg
import numpy as np
import scipy.optimize as so
from jax.flatten_util import ravel_pytree

from . import nodes as N
from .evaluator import Let, group_defs, poison, src, walk
from .values import (PRECISION, UNKNOWN, ChebConst, ChebFn, ChebNFn, Closure, Fn, Range, SelError,
                     Selection, Slot, SlotRef, Thunk, Uninit, Witness)

GRADIENT_METHODS = {"newton", "lbfgs", "adam", "sgd", "lsq", "gda", "rule"}
STOCHASTIC = {"adam", "sgd", "gda", "rule"}   # fresh noise (and minibatches) every step
FREE_METHODS = {"grid", "nelder"}
SADDLE_METHODS = {"eg"}                     # extragradient: min-max games only
SELECTING = {"argmin", "argmax"}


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
    steps: int | None = None        # step count for via rule(step)
    stages: list | None = None      # chained solvers (via lbfgs(100) >> newton): [(method, args)]


def strategy_plan(ev, label: str, via) -> Plan:
    from .parser import parse

    plan = Plan()
    stmt = None
    if via is None:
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
    else:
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
            args = [ev.value(ev.eval(a, ev.prog.globals)) for a in solver.args]
        else:
            raise SelError(f"unknown solver {src(solver)}")
        if method == "extragradient":
            method = "eg"
        if method not in GRADIENT_METHODS | FREE_METHODS | SADDLE_METHODS:
            raise SelError(f"unknown solver '{method}'; available: "
                           + ", ".join(sorted(GRADIENT_METHODS | FREE_METHODS | {"extragradient"})))
        max_args = {"adam": 2, "sgd": 2, "gda": 2, "eg": 2, "newton": 1, "lsq": 1, "lbfgs": 1,
                    "grid": 1, "nelder": 0, "rule": 1}[method]
        if len(args) > max_args:
            what = ("the step function" if method == "rule"
                    else "its iteration count" if max_args == 1
                    else "none" if max_args == 0 else "(lr, steps)")
            raise SelError(f"{method} takes at most {max_args} argument(s) ({what}); "
                           f"learning rates belong to the stochastic solvers: via adam(lr, steps)")
        return method, args

    def flatten(sv):
        if isinstance(sv, N.BinOp) and sv.op == ">>":
            return flatten(sv.left) + flatten(sv.right)
        return [sv]

    chain = flatten(stmt.solver)
    if len(chain) > 1:
        # via lbfgs(100) >> newton: each solver starts where the last stopped
        plan.stages = [one(sv) for sv in chain]
        for m, _ in plan.stages:
            if m not in {"adam", "sgd", "newton", "lbfgs", "lsq"}:
                raise SelError(f"'{m}' cannot be chained with >>; chain stages come from "
                               "adam, sgd, lbfgs, newton (and lsq)")
        plan.stages = [("newton" if m == "lsq" else m, a) for m, a in plan.stages]
        plan.method, plan.args = plan.stages[-1]
    else:
        plan.method, plan.args = one(stmt.solver)

    for opt in stmt.options:
        if opt.key == "disc":
            v = opt.value
            if not (isinstance(v, N.Call) and isinstance(v.fn, N.Name)):
                raise SelError(f"disc needs a basis such as cheb(32), got {src(v)}")
            plan.disc[opt.target] = (v.fn.id, [ev.value(ev.eval(a, ev.prog.globals)) for a in v.args])
        elif opt.key == "seeds":
            v = ev.eval(opt.value, ev.prog.globals)
            if isinstance(v, Range):
                plan.seeds = list(range(int(v.lo), int(v.hi) + 1))
            else:
                plan.seeds = list(range(int(ev.value(v))))
        elif opt.key == "iterations":
            plan.iterations = int(ev.value(ev.eval(opt.value, ev.prog.globals)))
        elif opt.key == "batch":
            plan.batch = int(ev.value(ev.eval(opt.value, ev.prog.globals)))
        elif opt.key == "samples":
            plan.samples = int(ev.value(ev.eval(opt.value, ev.prog.globals)))
        elif opt.key == "warmup":
            plan.warmup = int(ev.value(ev.eval(opt.value, ev.prog.globals)))
        elif opt.key == "decay":
            if not (isinstance(opt.value, N.Name) and opt.value.id == "cosine"):
                raise SelError(f"unknown decay '{src(opt.value)}'; only 'decay cosine' is supported")
            plan.decay = "cosine"
        elif opt.key == "measure":
            plan.measure = int(ev.value(ev.eval(opt.value, ev.prog.globals)))
        elif opt.key == "quad":
            plan.quad = int(ev.value(ev.eval(opt.value, ev.prog.globals)))
        elif opt.key == "start":
            # start x0 (one variable) or start a: a0, named per variable
            plan.start[opt.target or ""] = ev.value(ev.eval(opt.value, ev.prog.globals))
        elif opt.key == "steps":
            plan.steps = int(ev.value(ev.eval(opt.value, ev.prog.globals)))
        elif opt.key == "inner":
            pass            # inner strategies are chosen by the inner selection's own label
        else:
            raise SelError(f"unknown strategy option '{opt.key}'")
    if plan.steps is not None and plan.method != "rule":
        raise SelError("'steps' sets the step count of a step rule (via rule(step) steps 500); "
                       "adam and sgd take it as their second argument (via adam(lr, steps)), "
                       "and newton and lbfgs as their only one (via newton(80))")
    return plan


# ---------------------------------------------------------------- decision variables

@dataclass
class Group:
    name: str
    slots: list
    kind: str               # var | fun | module | params
    obj: object = None


def collect_params(node) -> list:
    """?names owned by this selection (not by selections nested inside it)."""
    out = []

    def visit(e, top):
        if isinstance(e, N.Binder) and e.kind in SELECTING and not top:
            return
        if isinstance(e, N.Param) and e.name not in out:
            out.append(e.name)
        if hasattr(e, "__dataclass_fields__"):
            for f in e.__dataclass_fields__:
                v = getattr(e, f)
                for x in (v if isinstance(v, tuple) else (v,)):
                    if hasattr(x, "__dataclass_fields__"):
                        visit(x, False)

    visit(node, True)
    return out


KINKED = {"relu", "abs", "min", "max", "clip", "sign", "floor", "mod"}


def call_bodies(ev, body, env) -> list:
    """(tree, env) pairs: the body itself, then the bodies of the program-
    defined functions it calls, followed transitively (the seen set bounds the
    walk, so there is no depth limit to fall off -- SEL-23). The solver's
    syntax scans -- integrals, domains, kinks -- iterate over these, so moving
    an expression into a helper changes nothing (SEL-11). A call's evaluable
    arguments are bound to the helper's parameters, so a bound passed as an
    argument (J(u, 10)) can still be read (SEL-23)."""
    out, seen = [(body, env)], set()
    frontier = out
    while frontier:
        nxt = []
        for tree, e in frontier:
            if e is None:
                continue
            for n in walk(tree):
                fn = getattr(n, "fn", None)
                if not (isinstance(n, (N.App, N.Call)) and isinstance(fn, N.Name)):
                    continue
                if fn.id in seen:
                    continue
                seen.add(fn.id)
                try:
                    v = ev.lookup(e, fn.id) if ev is not None and e.has(fn.id) else None
                except Exception:
                    v = None
                if isinstance(v, Closure):
                    henv = v.env
                    bound = {}
                    for p, a in zip(v.params, getattr(n, "args", ())):
                        try:
                            av = ev.value(ev.eval(a, e))
                            if not poison(av) and not isinstance(av, jax.core.Tracer):
                                bound[p] = av
                        except Exception:
                            continue
                    if bound:
                        henv = henv.child(bound)
                    nxt.append((v.body, henv))
        out += nxt
        frontier = nxt
    return out


def nonsmooth_parts(node, ev=None, env=None) -> list:
    found = []
    for tree, _ in call_bodies(ev, node.body, env):
        # mod/floor inside an index expression (v[mod(i + 1, n)]) wrap a bound
        # integer, not the unknown: the objective stays smooth there, so they
        # must not draw the piecewise-constant warning
        shielded = set()
        for n in walk(tree):
            if isinstance(n, N.Index):
                for a in n.args:
                    shielded.update(id(sub) for sub in walk(a))
        for n in walk(tree):
            if isinstance(n, N.Name) and n.id in KINKED:
                if n.id in ("mod", "floor") and id(n) in shielded:
                    continue
                found.append(n.id)
            elif isinstance(n, N.Norm) and n.sub == "1":
                found.append("an L1 norm")
            elif isinstance(n, N.Binder) and n.kind in ("min", "max") and n is not node:
                found.append(f"{n.kind}[...]")
    return sorted(set(found))


def find_domain(ev, node, env):
    saw = None
    for tree, e in call_bodies(ev, node.body, env):
        for n in walk(tree):
            if isinstance(n, N.Binder) and n.kind == "int" and n.binds \
                    and isinstance(n.binds[0], N.BindIn):
                saw = n
                try:
                    r = ev.eval(n.binds[0].domain, e if e is not None else env)
                except SelError:
                    continue
                if isinstance(r, Range):
                    return float(np.asarray(r.lo)), float(np.asarray(r.hi))
    if saw is not None:
        # an integral exists but its range cannot be read here: refusing beats
        # silently fitting the unknown on [-1, 1] and never converging (SEL-23)
        raise SelError(f"cannot read the integration range in {src(saw)} to give the function "
                       f"unknown its domain: write the range where it can be evaluated, "
                       f"e.g. int[t: 0..10]")
    # no integral anywhere (helpers included): the unknown is evaluated only at
    # sampled points, so it lives on the Chebyshev native interval
    return -1.0, 1.0


def find_domain_n(ev, node, env, d: int):
    """Domains for a d-variable unknown, from the first d-dimensional integral
    in the body or in the helpers it calls."""
    saw = None
    for tree, e in call_bodies(ev, node.body, env):
        for n in walk(tree):
            if isinstance(n, N.Binder) and n.kind == "int" and len(n.binds) >= d \
                    and all(isinstance(b, N.BindIn) for b in n.binds):
                saw = n
                try:
                    rs = [ev.eval(b.domain, e if e is not None else env) for b in n.binds[:d]]
                except SelError:
                    continue
                if all(isinstance(r, Range) for r in rs):
                    return [(float(np.asarray(r.lo)), float(np.asarray(r.hi))) for r in rs]
    if saw is not None:
        raise SelError(f"cannot read the integration ranges in {src(saw)} to give the function "
                       f"unknown its domains: write the ranges where they can be evaluated, "
                       f"e.g. int[x: 0..1, y: 0..1]")
    return [(-1.0, 1.0)] * d


def type_shape(ev, t, env) -> tuple:
    if isinstance(t, N.TShape):
        return tuple(int(np.asarray(ev.value(ev.eval(e, env)))) for e in t.shape)
    if isinstance(t, N.TBase) and t.name == "R":
        return () if t.shape is None else type_shape(ev, N.TShape(t.shape), env)
    raise SelError(f"cannot select over values of type {t}")


def collocate(ev, c, env, free: tuple, fun):
    """A constraint with free continuous variables (st div(u)(x, y) = 0) holds
    over the domain of the selection's function unknown: the residual is
    evaluated on a Gauss grid, one point per Chebyshev coefficient per axis.
    Free names pair with the unknown's axes in sorted order."""
    if fun is None:
        raise SelError(f"constraint {src(c)} has free names ({', '.join(free)}) that index "
                       "nothing, and the selection has no function unknown to give them a domain")
    if isinstance(fun, ChebNFn):
        domains = fun.domains
        ns = fun.slot.shape[1:] if fun.out else fun.slot.shape
    else:
        domains = [(fun.a, fun.b)]
        ns = fun.slot.shape
    names = tuple(sorted(free))
    if len(names) > len(domains):
        raise SelError(f"constraint {src(c)} has {len(names)} free names but the function "
                       f"unknown has {len(domains)} variables")
    body = N.BinOp("-", c.left, c.right)
    if ev.discovery:
        mid = {n: 0.5 * (domains[k][0] + domains[k][1]) for k, n in enumerate(names)}
        return ev.value(ev.eval(body, env.child(mid)))
    axes = []
    for k, n in enumerate(names):
        a, b = domains[k]
        x, _ = np.polynomial.legendre.leggauss(int(ns[k]) if k < len(ns) else 12)
        axes.append(0.5 * (b - a) * x + 0.5 * (b + a))
    P = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], axis=1)

    def f(p):
        bound = {n: p[k] for k, n in enumerate(names)}
        return jnp.ravel(jnp.asarray(ev.value(ev.eval(body, env.child(bound))),
                                     dtype=jnp.float64))

    return jnp.ravel(jax.vmap(f)(jnp.asarray(P)))


def residual(ev, c, env, fun=None):
    while isinstance(c, Let):                     # constraints that use where-definitions
        env = env.child()
        for name, group in group_defs(c.defs).items():
            env.vars[name] = Thunk(lambda g=group, e=env: ev.def_value(g, e), name)
        c = c.body
    if not (isinstance(c, N.BinOp) and c.op in ("=", "<=", "<", ">=", ">")):
        raise SelError(f"constraint {src(c)} must be a comparison (=, <=, >=)")
    free = ev.free_indices(c, env)
    loose = () if free else ev.free_names(c, env)
    if free or loose:                             # x[t+1] = A x[t] + B u[t]: one equation per t;
        if free:                                  # continuous free names hold at collocation points
            try:
                _, _, vals = ev.index_grid(free, N.BinOp("-", c.left, c.right), env)
            except SelError as err:
                # only the free index's own missing range makes this a collocation
                # constraint; an unrelated failure inside the body (say, a
                # recurrence whose length cannot be told) is the real error
                if getattr(err, "index_range", None) not in free:
                    raise
                vals = collocate(ev, c, env, free, fun)
        else:
            vals = collocate(ev, c, env, loose, fun)
        d = UNKNOWN if vals is None or poison(vals) else vals
        if d is UNKNOWN:
            return ("eq" if c.op == "=" else "ineq"), d
        return ("eq", d) if c.op == "=" else ("ineq", d if c.op in ("<=", "<") else -d)
    left = ev.value(ev.eval(c.left, env))
    right = ev.value(ev.eval(c.right, env))
    # a bound like x >= 0 broadcasts, so a scalar side says nothing about x's shape
    if (isinstance(left, Uninit) and jnp.ndim(right) == 0 and not isinstance(right, Uninit)) or \
            (isinstance(right, Uninit) and jnp.ndim(left) == 0 and not isinstance(left, Uninit)):
        return ("eq" if c.op == "=" else "ineq"), UNKNOWN
    d = ev.arith("-", left, right)
    if poison(d):
        return "ineq", d
    if c.op == "=":
        return "eq", d
    if c.op in ("<=", "<"):
        return "ineq", d
    return "ineq", -d


# ---------------------------------------------------------------- solve

_DEPTH = [0]


def maybe_jit(f):
    """Compile at the top level; run eagerly inside another solve.

    An inner selection is re-solved for every evaluation of the outer
    objective, each time with a new closure, so compiling it would mean
    recompiling every time. Eager execution reuses JAX's per-operation cache.
    """
    return jax.jit(f) if _DEPTH[0] <= 1 else f


def solve(ev, sel: Selection, via=None, fresh: bool = False, start: dict | None = None) -> Witness:
    if sel.witness is not None and via is None and not fresh:
        return sel.witness
    _DEPTH[0] += 1
    try:
        with ev.mode(discovery=False, tracing=False, touched=None, uninit=None, nested_seen=False):
            w = _solve(ev, sel, via, start)
        w.dtype = PRECISION.name          # the witness names its working precision
    finally:
        _DEPTH[0] -= 1
    if (via is None and start is None) or fresh:
        # a top-level run stores its witness even under an override, so every
        # later reference to the selection sees the solution the run returned,
        # not a silent re-solve with the program's own strategy (SEL-4)
        sel.witness = w
    return w


def _solve(ev, sel: Selection, via, start: dict | None = None) -> Witness:
    label = sel.label or sel.node.kind
    plan = strategy_plan(ev, label, via)
    if start:
        plan.start.update(start)
    modes = {}
    if plan.samples:
        modes["samples"] = plan.samples
    if plan.quad:
        modes["quad"] = plan.quad
    if modes:
        with ev.mode(**modes):
            return _solve_plan(ev, sel, plan, label)
    return _solve_plan(ev, sel, plan, label)


def declare(ev, node, env, plan: Plan, label: str):
    """The decision variables of one selection: (env entries, groups, constraints, positive vars)."""
    implicit = collect_params(node)
    binds = [N.BindVar(n) for n in implicit] + list(node.binds)
    local, groups, cons, positive = {}, [], list(node.constraints), set()
    for b in binds:
        if isinstance(b, N.BindVar):
            if b.name not in implicit and env.has(b.name):
                existing = ev.lookup(env, b.name)
                if isinstance(existing, Fn) and existing.slots(ev):
                    groups.append(Group(b.name, existing.slots(ev), "module", existing))
                    continue
            slot = Slot(b.name)
            local[b.name] = SlotRef(slot)
            groups.append(Group(b.name, [slot], "var"))
        elif isinstance(b, N.BindType):
            if isinstance(b.type, N.TFun):
                d = len(b.type.arg.items) if isinstance(b.type.arg, N.TTuple) else 1
                res = b.type.res
                out = None                       # u: (R, ..) -> R[k]: one series per component
                if isinstance(res, N.TShape) and len(res.shape) == 1:
                    out = int(np.asarray(ev.value(ev.eval(res.shape[0], env))))
                elif isinstance(res, N.TBase) and res.name == "R" and res.shape is not None:
                    if len(res.shape) != 1:
                        raise SelError(f"'{b.name}': a function unknown returns a scalar or a "
                                       "vector (R or R[k]), not a higher tensor")
                    out = int(np.asarray(ev.value(ev.eval(res.shape[0], env))))
                elif not (isinstance(res, N.TBase) and res.name == "R"):
                    raise SelError(f"'{b.name}': a function unknown returns R or R[k]")
                default = ("cheb", [24]) if d <= 2 else None
                basis, args = plan.disc.get(b.name) or default or (None, None)
                if basis is None:
                    raise SelError(f"'{b.name}' is a function of {d} variables; say how to "
                                   f"discretise it, e.g. {label} via newton disc "
                                   f"{b.name}: cheb({', '.join(['8'] * d)})")
                if basis != "cheb":
                    raise SelError(f"discretisation '{basis}' is not supported yet; use cheb(n)")
                if d >= 2 or out is not None:
                    # u: (R, ..., R) -> R or R[k]: a tensor-product Chebyshev series
                    ns = [int(args[k]) if k < len(args) else int(args[0]) for k in range(d)]
                    slot = Slot(b.name, ((out,) if out else ()) + tuple(ns))
                    domains = find_domain_n(ev, node, env, d) if d >= 2 \
                        else [find_domain(ev, node, env)]
                    f = ChebNFn(b.name, slot, domains, out=out)
                else:
                    lo, hi = find_domain(ev, node, env)
                    slot = Slot(b.name, (int(args[0]),))
                    f = ChebFn(b.name, slot, lo, hi)
                local[b.name] = f
                groups.append(Group(b.name, [slot], "fun", f))
            else:
                slot = Slot(b.name, type_shape(ev, b.type, env))
                local[b.name] = SlotRef(slot)
                groups.append(Group(b.name, [slot], "var"))
        elif isinstance(b, N.BindRel):
            if b.type is not None:               # @[p: [3] >= 0]: a shaped, bounded variable
                slot = Slot(b.name, type_shape(ev, b.type, env))
            else:
                slot = Slot(b.name)
                slot.fallback = ()               # a bound alone suggests a scalar
            local[b.name] = SlotRef(slot)
            groups.append(Group(b.name, [slot], "var"))
            cons.append(N.BinOp(b.op, N.Name(b.name), b.expr))
            if b.op in (">=", ">") and b.expr == N.Num("0"):
                positive.add(b.name)
        else:
            raise SelError(f"cannot select over '{src(b)}' in {label}")
    return local, groups, cons, positive


@dataclass
class Problem:
    node: object
    label: str
    groups: list
    decision: list
    cons: list
    positive: set
    env: object
    x0: object
    unravel: object
    sign: float
    F: object
    RES: object
    nested: bool
    nested_constrained: bool


def _set_start(ev, slot, name, val, label):
    import jax.numpy as jnp
    v = jnp.asarray(val, dtype=jnp.float64)
    if slot.shape is not None and tuple(v.shape) != tuple(slot.shape):
        raise SelError(f"the start for '{name}' has shape {tuple(v.shape)}, "
                       f"but '{name}' has shape {tuple(slot.shape)}")
    slot.shape = tuple(v.shape)
    ev.store.values[slot.id] = v


def apply_start(ev, groups: list, start: dict, label: str) -> dict:
    """Seed the store with explicit starting values (start a: a0 / run(start={...})).

    Returns the entries naming module parameters (dotted, like "attn0.Wq"):
    those slots do not exist until the objective is first evaluated, so the
    caller applies them after discovery with apply_module_start."""
    named = {g.name: g for g in groups if g.kind in ("var", "fun")}
    deferred = {}
    for key, val in start.items():
        if key == "":
            if len(named) != 1:
                raise SelError(f"'{label}' selects over several variables; name the start's "
                               f"target, e.g. start {sorted(named)[0] if named else 'x'}: v0")
            g = next(iter(named.values()))
        elif key in named:
            g = named[key]
        elif "." in key:
            deferred[key] = val               # a module parameter's qualified name
            continue
        else:
            raise SelError(f"'{label}' has no variable '{key}' to start from; its variables are: "
                           + (", ".join(sorted(named)) or "only module parameters "
                              "(name those with their qualified names, e.g. attn0.Wq)"))
        _set_start(ev, g.slots[0], g.name, val, label)
    return deferred


def apply_module_start(ev, decision: list, start: dict, label: str):
    """Seed module parameters by their qualified names ("attn0.Wq"), once
    discovery has instantiated them -- a solved witness's values dict round-trips:
    run(start={k: np.asarray(v) for k, v in w.values.items() if "." in k})."""
    by_name = {s.name: s for s in decision if s.owner}
    for key, val in start.items():
        if key not in by_name:
            raise SelError(f"'{label}' has no module parameter '{key}' to start from; "
                           f"its module parameters are: {', '.join(sorted(by_name)) or 'none'}")
        _set_start(ev, by_name[key], key, val, label)


def setup(ev, sel: Selection, plan: Plan, label: str) -> Problem:
    """Decision variables, shapes, and the objective/constraints as functions of one flat vector."""
    node, env = sel.node, sel.env
    local, groups, cons, positive = declare(ev, node, env, plan, label)
    deferred = apply_start(ev, groups, plan.start, label) if plan.start else {}
    env2 = env.child(local)

    fun0 = next((g.obj for g in groups if g.kind == "fun"), None)

    # 2. shapes (constraints first: simple bounds like l >= 0 fix shapes early)
    def everything():
        for c in cons:
            residual(ev, c, env2, fun0)
        ev.eval(node.body, env2)

    with ev.mode(nested_seen=False, nested_constrained=False):
        touched = ev.discover(everything)
        nested, nested_constrained = ev.nested_seen, ev.nested_constrained

    if node.bare:
        chosen = {s.id for g in groups for s in g.slots}
        extra = [s for s in touched.values()
                 if s.owner and s.id not in chosen and s.id not in ev.overrides]
        if extra:
            groups.append(Group("parameters", extra, "params"))
    decision = [s for g in groups for s in g.slots]
    if not decision:
        msg = f"'{label}' has nothing to choose: add ?x variables or name them in @[...]"
        if nested:
            msg += ("; the objective calls an inner selection, and what that selection solves "
                    "for (its variables, and any network parameters its objective touches) "
                    "belongs to it, not to '" + label + "' -- differentiating through an inner "
                    "selection over network parameters is not supported yet")
        raise SelError(msg)

    # one eager evaluation at a generic random point decides (and verifies)
    # separable grid integration, so the traced solve can use the fast path
    if not nested and any(isinstance(n_, N.Binder) and n_.kind == "int" and len(n_.binds) > 1
                          for n_ in walk(node)):
        try:
            rnd = {s: jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(23), s.id),
                                        s.shape or ()) for s in decision}
            with ev.override(rnd), ev.mode(tracing=False):
                ev.eval(node.body, env2)
        except Exception:
            pass

    if deferred:                      # module-parameter starts, now that they exist
        apply_module_start(ev, decision, deferred, label)

    # 3. objective and constraints as functions of one flat vector
    sign = -1.0 if node.kind in ("argmax", "max") else 1.0
    x0, unravel = ravel_pytree([jnp.asarray(ev.read(s), dtype=jnp.float64) for s in decision])
    if ev.warm_start is not None and label == ev.warm_label and jnp.size(ev.warm_start) == x0.size:
        x0 = jnp.ravel(jnp.asarray(ev.warm_start, dtype=jnp.float64))     # continue from the last iterate

    def bind(x):
        return ev.override(dict(zip(decision, unravel(x))))

    def stochastic(key):
        return ev.mode(step_key=key, batch=plan.batch if key is not None else None)

    def F(x, tracing=True, key=None):
        with bind(x), ev.mode(tracing=tracing), stochastic(key):
            return sign * ev.scalar(ev.eval(node.body, env2), label)

    def RES(x, tracing=True, key=None):
        with bind(x), ev.mode(tracing=tracing), stochastic(key):
            eq, ineq = [], []
            for c in cons:
                kind, r = residual(ev, c, env2, fun0)
                (eq if kind == "eq" else ineq).append(jnp.ravel(jnp.asarray(r, dtype=jnp.float64)))
            cat = lambda xs: jnp.concatenate(xs) if xs else jnp.zeros(0)
            return cat(eq), cat(ineq)

    return Problem(node, label, groups, decision, cons, positive, env2, x0, unravel, sign, F, RES,
                   nested, nested_constrained)


def is_saddle(ev, node, env) -> bool:
    """@[x] ^[y] f  or  @+[x] _[y] f, with continuous inner variables."""
    inner = node.body
    if not (isinstance(inner, N.Binder) and node.kind in ("argmin", "min", "argmax", "max")):
        return False
    opposite = {"argmin": "max", "min": "max", "argmax": "min", "max": "min"}[node.kind]
    if inner.kind != opposite:
        return False
    return any(isinstance(b, (N.BindType, N.BindRel)) or
               (isinstance(b, N.BindVar) and env.has(b.name)) for b in inner.binds)


def solve_saddle(ev, sel: Selection, plan: Plan, label: str) -> Witness:
    """Two-player zero-sum game: alternating gradient descent-ascent."""
    node, env = sel.node, sel.env
    inner = node.body
    if node.constraints or inner.constraints:
        raise SelError(f"'{label}': constraints in min-max problems are not supported yet")
    o_local, o_groups, o_cons, _ = declare(ev, node, env, plan, label)
    env2 = env.child(o_local)
    i_local, i_groups, i_cons, _ = declare(ev, inner, env2, plan, label)
    if o_cons or i_cons:
        raise SelError(f"'{label}': bounds on min-max variables are not supported yet")
    if plan.start:
        apply_start(ev, o_groups + i_groups, plan.start, label)
    env3 = env2.child(i_local)
    touched = ev.discover(lambda: ev.eval(inner.body, env3))
    if node.bare:
        taken = {s.id for g in o_groups + i_groups for s in g.slots}
        extra = [s for s in touched.values() if s.owner and s.id not in taken and s.id not in ev.overrides]
        if extra:
            o_groups.append(Group("parameters", extra, "params"))
    xs = [s for g in o_groups for s in g.slots]
    ys = [s for g in i_groups for s in g.slots]
    if not xs or not ys:
        raise SelError(f"'{label}': both players need variables to choose")
    x0, ux = ravel_pytree([jnp.asarray(ev.read(s), dtype=jnp.float64) for s in xs])
    y0, uy = ravel_pytree([jnp.asarray(ev.read(s), dtype=jnp.float64) for s in ys])
    outer_sign = 1.0 if node.kind in ("argmin", "min") else -1.0      # minimiser of outer_sign * f

    def f(x, y, key=None):
        with ev.override({**dict(zip(xs, ux(x))), **dict(zip(ys, uy(y)))}), \
                ev.mode(tracing=True, step_key=key, batch=plan.batch if key is not None else None):
            return outer_sign * ev.scalar(ev.eval(inner.body, env3), label)

    method = plan.method or "gda"
    if method not in ("gda", "adam", "eg"):
        raise SelError(f"'{label}' is a min-max game; solve it with via gda(lr, steps), "
                       "via adam(lr, steps) or via extragradient(lr, steps)")
    lr = float(plan.args[0]) if plan.args else (0.01 if method == "adam" else 0.05)
    steps = int(plan.args[1]) if len(plan.args) > 1 else 5000
    gx = jax.jit(jax.grad(f, argnums=0))
    gy = jax.jit(jax.grad(f, argnums=1))
    b1, b2, eps = 0.9, 0.999, 1e-8

    if method == "eg":
        # extragradient: evaluate the gradient at a half step, then step from
        # the original point -- converges on smooth convex-concave games where
        # simultaneous/alternating GDA cycles. Deterministic: no fresh noise.
        @jax.jit
        def eg_step(x, y):
            xh, yh = x - lr * gx(x, y), y + lr * gy(x, y)
            return x - lr * gx(xh, yh), y + lr * gy(xh, yh)

        x, y, it = x0, y0, 0
        for it in range(1, steps + 1):
            x, y = eg_step(x, y)
            if it % 50 == 0 and float(max(jnp.linalg.norm(gx(x, y)),
                                          jnp.linalg.norm(gy(x, y)))) <= 1e-10:
                break
        gnx, gny = float(jnp.linalg.norm(gx(x, y))), float(jnp.linalg.norm(gy(x, y)))
        fx = float(jax.jit(f)(x, y))
        for s, v in zip(xs, ux(x)):
            ev.store.values[s.id] = v
        for s, v in zip(ys, uy(y)):
            ev.store.values[s.id] = v
        values = {}
        for g in o_groups + i_groups:
            if g.kind == "var":
                values[g.name] = np.asarray(ev.store.values[g.slots[0].id])
            else:
                for s in g.slots:
                    values[s.name] = np.asarray(ev.store.values[s.id])
        objective = outer_sign * fx
        scale = 1.0 + abs(objective)
        picks = [jnp.asarray(values[g.name]) if g.kind == "var" else g.obj for g in o_groups]
        value = objective if node.kind in ("min", "max") else (picks[0] if len(picks) == 1 else tuple(picks))
        eg_conv = grad_converged(max(gnx, gny), objective)
        return Witness(label=label, kind=node.kind, values=values, value=value, objective=objective,
                       violation=0.0, method=describe("extragradient", plan), iterations=it,
                       converged=eg_conv, grad_norm=max(gnx, gny),
                       reason="gradient" if eg_conv else "iteration limit",
                       note=("saddle point by extragradient (deterministic); the gradient norm "
                             "covers both players; for non-convex games this is a local "
                             "equilibrium at best"))

    @jax.jit
    def step(x, y, mx, vx, my, vy, t, key):
        dx = jax.grad(f, argnums=0)(x, y, jax.random.fold_in(key, 0))
        if method == "adam":
            mx, vx = b1 * mx + (1 - b1) * dx, b2 * vx + (1 - b2) * dx * dx
            dx = (mx / (1 - b1 ** t)) / (jnp.sqrt(vx / (1 - b2 ** t)) + eps)
        x = x - lr * dx                                   # minimiser moves first
        dy = jax.grad(f, argnums=1)(x, y, jax.random.fold_in(key, 1))
        if method == "adam":
            my, vy = b1 * my + (1 - b1) * dy, b2 * vy + (1 - b2) * dy * dy
            dy = (my / (1 - b1 ** t)) / (jnp.sqrt(vy / (1 - b2 ** t)) + eps)
        y = y + lr * dy                                   # then the maximiser responds
        return x, y, mx, vx, my, vy

    x, y = x0, y0
    mx = vx = jnp.zeros_like(x0)
    my = vy = jnp.zeros_like(y0)
    base = jax.random.PRNGKey(ev.store.seed)
    for t in range(1, steps + 1):
        x, y, mx, vx, my, vy = step(x, y, mx, vx, my, vy, float(t), jax.random.fold_in(base, t))
    gnx, gny = float(jnp.linalg.norm(gx(x, y))), float(jnp.linalg.norm(gy(x, y)))
    fx = float(jax.jit(f)(x, y))
    for s, v in zip(xs, ux(x)):
        ev.store.values[s.id] = v
    for s, v in zip(ys, uy(y)):
        ev.store.values[s.id] = v
    values = {}
    for g in o_groups + i_groups:
        if g.kind == "var":
            values[g.name] = np.asarray(ev.store.values[g.slots[0].id])
        else:
            for s in g.slots:
                values[s.name] = np.asarray(ev.store.values[s.id])
    objective = outer_sign * fx
    scale = 1.0 + abs(objective)
    picks = [jnp.asarray(values[g.name]) if g.kind == "var" else g.obj for g in o_groups]
    value = objective if node.kind in ("min", "max") else (picks[0] if len(picks) == 1 else tuple(picks))
    return Witness(label=label, kind=node.kind, values=values, value=value, objective=objective,
                   violation=0.0, method=describe(method, plan), iterations=steps,
                   converged=(max(gnx, gny) <= PRECISION.grad_tol * scale) or None, grad_norm=max(gnx, gny),
                   reason="budget",
                   note=("saddle point by alternating gradient descent-ascent with fresh noise"
                         + (f" and minibatches of {plan.batch}" if plan.batch else "")
                         + " each step; the gradient norm covers both players on the full data; "
                         "for non-convex games this is a local equilibrium at best"))


def _mentions(e, names: set) -> bool:
    for n in walk(e):
        if isinstance(n, N.Name) and n.id in names:
            return True
        if isinstance(n, N.Param) and n.name in names:
            return True
    return False


def _bound_target(e, var_names: set):
    """(name, constant index tuple) when e is a decision variable or an
    integer-indexed element of one; None otherwise."""
    if isinstance(e, N.Name) and e.id in var_names:
        return e.id, ()
    if isinstance(e, N.Param) and e.name in var_names:
        return e.name, ()
    if isinstance(e, N.Index) and isinstance(e.base, N.Name) and e.base.id in var_names:
        idx = []
        for a in e.args:
            if not (isinstance(a, N.Num) and a.text.isdigit()):
                return None
            idx.append(int(a.text))
        return e.base.id, tuple(idx)
    return None


def box_bounds(ev, pb: Problem, partial: bool = False):
    """(lo, hi) arrays over the flat vector when every constraint is a simple
    bound (x >= c, x[i] <= c) on a decision variable with a constant other
    side; None otherwise. Simple bounds go straight to L-BFGS-B instead of
    the augmented-Lagrangian outer loop (BUG-7).

    With `partial`, other constraints are skipped instead of refusing: the
    bounds found (None if there are none) go to the augmented Lagrangian's
    inner L-BFGS-B, which projects iterates and the convergence-check
    gradient, so a solution at an active bound is judged by the projected
    gradient -- the one that actually vanishes there."""
    var_slots = {g.name: g.slots[0] for g in pb.groups if g.kind == "var"}
    offsets, off = {}, 0
    found = False
    for s in pb.decision:
        size = int(np.prod(s.shape, dtype=int)) if s.shape else 1
        offsets[s.id] = (off, s.shape or ())
        off += size
    lo, hi = np.full(off, -np.inf), np.full(off, np.inf)
    flip = {">=": "<=", "<=": ">=", ">": "<", "<": ">"}
    for c in pb.cons:
        if isinstance(c, Let) or not (isinstance(c, N.BinOp) and c.op in flip):
            if partial:
                continue
            return None
        left, right, op = c.left, c.right, c.op
        if _bound_target(left, set(var_slots)) is None:
            left, right, op = right, left, flip[op]
        tgt = _bound_target(left, set(var_slots))
        if tgt is None or _mentions(right, set(var_slots)):
            if partial:
                continue
            return None
        name, idx = tgt
        try:
            bound = float(np.asarray(ev.value(ev.eval(right, pb.env))))
        except Exception:
            if partial:
                continue
            return None
        o, shape = offsets[var_slots[name].id]
        mask = np.zeros(shape or (), bool)
        if idx:
            if len(idx) > len(shape):
                if partial:
                    continue
                return None
            try:
                mask[idx] = True
            except IndexError:
                if partial:
                    continue
                return None
        else:
            mask[...] = True
        pos = o + np.flatnonzero(np.ravel(mask))
        found = True
        if op in (">=", ">"):
            lo[pos] = np.maximum(lo[pos], bound)
        else:
            hi[pos] = np.minimum(hi[pos], bound)
    if np.any(lo > hi) or (partial and not found):
        return None
    return lo, hi


def is_quadratic(F, x0) -> bool:
    """Constant-Hessian test: the same Hessian-vector product at two points."""
    try:
        g = jax.grad(lambda z: F(z))
        key = jax.random.PRNGKey(0)
        x0 = jnp.asarray(x0, dtype=jnp.float64)
        v = jax.random.normal(key, x0.shape)
        hv = lambda z: jax.jvp(g, (z,), (v,))[1]
        a = hv(x0)
        b = hv(x0 + jax.random.normal(jax.random.fold_in(key, 1), x0.shape))
        if not (bool(jnp.all(jnp.isfinite(a))) and bool(jnp.all(jnp.isfinite(b)))):
            return False
        scale = float(jnp.max(jnp.abs(a))) + 1e-12
        return float(jnp.max(jnp.abs(a - b))) <= 1e-9 * scale
    except Exception:
        return False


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
        H = _hessian_fn(lambda z: F(z))(x)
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
    if lmin < -1e-8 * lmax:
        # confidently negative curvature; mildly negative values near zero can
        # be an epsilon-converged point's noise and go to the directional test
        return "saddle", (f"the gradient vanishes but this is a saddle point, not a {which}: "
                          f"the Hessian has a negative curvature direction -- try seeds 0..9 "
                          "or an explicit start (start x: v0 on the strategy line)")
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
                if d2 < -floor or d21 < -floor1:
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


def _solve_plan(ev, sel: Selection, plan: Plan, label: str) -> Witness:
    if is_saddle(ev, sel.node, sel.env):
        return solve_saddle(ev, sel, plan, label)
    pb = setup(ev, sel, plan, label)
    node, groups, decision, positive = pb.node, pb.groups, pb.decision, pb.positive
    x0, unravel, sign, F, RES = pb.x0, pb.unravel, pb.sign, pb.F, pb.RES
    # Gradients flow through inner selections (implicit differentiation) unless
    # an inner selection has constraints; then only derivative-free methods work.
    nested = pb.nested_constrained

    # Concrete (non-differentiated) evaluations: compiled unless the objective
    # contains an inner selection, which must run eagerly.
    if nested:
        Fval = lambda x: F(x, tracing=False)
        Rval = lambda x: RES(x, tracing=False)
    else:
        Fval, Rval = maybe_jit(F), maybe_jit(RES)

    # 4. solver
    method = plan.method
    has_params = any(g.kind in ("module", "params") for g in groups)
    if method in SADDLE_METHODS:
        raise SelError(f"'{label}': extragradient solves min-max games (@[x] ^[y] f)")
    if method == "lsq":
        method = "newton"
    kinks = nonsmooth_parts(node, ev, pb.env)
    if method is None:
        if nested:
            method = "grid" if x0.size == 1 else "nelder"
        elif has_params:
            method = "lbfgs"
        elif x0.size > NEWTON_DENSE_MAX:
            # a quadratic objective (constant Hessian) is one exact matrix-free
            # Newton step; anything else at this size runs L-BFGS
            method = "newton" if not kinks and not pb.cons and is_quadratic(F, x0) else "lbfgs"
        else:
            method = "newton"
    if nested and method in GRADIENT_METHODS:
        raise SelError(f"'{label}' contains an inner selection with inequality constraints, which "
                       "cannot be differentiated yet; use via grid(...) or via nelder")
    if (plan.warmup or plan.decay) and method not in ("adam", "sgd") \
            and not any(m in ("adam", "sgd") for m, _ in (plan.stages or [])):
        raise SelError(f"'{label}': warmup and decay schedule the learning rate of adam or sgd; "
                       "a step rule writes its own schedule")

    rule_inner, solver_args = None, plan.args
    if method == "rule":
        if not plan.args:
            raise SelError(f"'{label}': rule takes the step function, e.g. "
                           f"{label} via rule(step) steps 500, with "
                           "step(x, g, m) = (x - lr (mu m + g), mu m + g)")
        rule_inner = make_rule_solver(ev, plan.args[0], unravel, label)
        solver_args = [int(plan.steps)] if plan.steps else []

    bounds = box_bounds(ev, pb) if (pb.cons and method == "lbfgs" and not nested) else None
    starts, points, best = [], [], None
    for seed in (plan.seeds or [None]):
        if seed is None:
            xs = x0
            if method in GRADIENT_METHODS:
                # measure (stochastic only): trace F once on a fixed subsample, so this
                # check and the final witness measurement avoid a full-data pass
                with ev.mode(measure=plan.measure if method in STOCHASTIC else None):
                    f00 = float(Fval(xs))
                if not np.isfinite(f00):
                    raise SelError(
                        f"the objective of '{label}' is {f00:g} at its starting point, so a "
                        f"gradient method cannot begin; it is probably undefined there (a log or "
                        f"division at zero) -- reparameterise (e.g. exp), shift the start, or "
                        f"use via nelder")
        else:
            key = jax.random.PRNGKey(seed)
            vals = []
            for s in decision:
                key, k = jax.random.split(key)
                vals.append(s.initial(k, randomize=True))
            xs, _ = ravel_pytree([jnp.asarray(v, dtype=jnp.float64) for v in vals])
        if bounds is not None:
            # every constraint is a simple box bound: let L-BFGS-B project
            xb = jnp.clip(jnp.asarray(xs, dtype=jnp.float64), bounds[0], bounds[1])
            x, info = lbfgs(F, xb, *plan.args, bounds=list(zip(bounds[0], bounds[1])))
            eq, ineq = Rval(x)
            info["violation"] = float(max(jnp.max(jnp.abs(eq), initial=0.0),
                                          jnp.max(ineq, initial=0.0), 0.0))
        elif method in FREE_METHODS:
            Fc = lambda x: float(Fval(jnp.asarray(x)))
            Rc = lambda x: tuple(np.asarray(r) for r in Rval(jnp.asarray(x)))
            x, info = derivative_free(method, Fc, Rc, np.asarray(xs), plan.args,
                                      positive=bool(positive) and x0.size == 1)
        else:
            albounds = (box_bounds(ev, pb, partial=True)
                        if (pb.cons and method == "lbfgs" and not nested) else None)
            x = xs
            # via a >> b: each stage starts from the previous stage's point
            for m, a in (plan.stages or [(method, solver_args)]):
                x, info = constrained(m, F, RES, Rval, x, a,
                                      keyed=m in STOCHASTIC, seed=seed or 0,
                                      warmup=plan.warmup if m in ("adam", "sgd") else None,
                                      decay=plan.decay if m in ("adam", "sgd") else None,
                                      inner=rule_inner, bounds=albounds)
            if method in STOCHASTIC:
                # judge the result with fixed noise on the full data (or on `measure`
                # sampled rows), not on the last minibatch
                with ev.mode(measure=plan.measure):
                    gn = float(jnp.linalg.norm(maybe_jit(jax.grad(F))(jnp.asarray(x))))
                info["grad_norm"] = gn
                info["converged"] = None        # a step budget, not a convergence test
        with ev.mode(measure=plan.measure if method in STOCHASTIC else None):
            fx = float(Fval(x))
        starts.append(sign * fx)
        score = fx + 1e6 * info["violation"] ** 2
        if not np.isfinite(score):
            score = np.inf              # a non-finite run never wins multi-start (BUG-3)
        points.append((score, np.asarray(x, dtype=np.float64)))
        if best is None or score < best[0]:
            best = (score, x, info, fx)

    _, x, info, fx = best

    # for an argmin/argmax, the point is the answer: count distinct solutions
    distinct = None
    if len(starts) > 1 and node.kind in ("argmin", "argmax"):
        pts = [q for s, q in points if np.isfinite(s)]
        if pts:
            scale = 1.0 + max(float(np.linalg.norm(q)) for q in pts)
            reps: list = []
            for q in pts:
                if all(float(np.linalg.norm(q - r)) > 1e-3 * scale for r in reps):
                    reps.append(q)
            distinct = len(reps)

    # 5. commit and report
    for s, v in zip(decision, unravel(jnp.asarray(x))):
        ev.store.values[s.id] = v

    # one concrete evaluation at the solution: each inner selection re-solves
    # with its own strategy, and its witness goes on the outer one
    inner = []
    if pb.nested:
        log: list = []
        try:
            with ev.mode(inner_log=log):
                F(jnp.asarray(x), tracing=False)
        except Exception:
            pass        # best-effort: e.g. an inner selection under a vmapped expectation
        seen = set()
        for w in log:
            if w.label not in seen:
                seen.add(w.label)
                inner.append(w)
    values = {}
    for g in groups:
        if g.kind == "var":
            values[g.name] = np.asarray(ev.store.values[g.slots[0].id])
        elif g.kind == "fun":
            values[g.name] = BoundFn(ev, g.obj)
        else:
            for s in g.slots:
                values[s.name] = np.asarray(ev.store.values[s.id])
    objective = sign * fx
    if node.kind in ("min", "max"):
        value = jnp.asarray(objective)
    else:
        picks = []
        for g in groups:
            if g.kind == "var":
                picks.append(jnp.asarray(values[g.name]))
            elif g.kind in ("fun", "module"):
                picks.append(g.obj)
            else:
                picks.append({s.name: values[s.name] for s in g.slots})
        value = picks[0] if len(picks) == 1 else tuple(picks)

    # re-quadrature check: a solution can game a fixed Gauss rule by hiding all
    # the area between the last node and the wall; one extra evaluation at
    # double resolution catches that (the catenoid past critical separation)
    if (any(isinstance(n_, N.Binder) and n_.kind == "int"
            for tree_, _ in call_bodies(ev, node, pb.env) for n_ in walk(tree_))
            and method not in STOCHASTIC and info.get("converged") and np.isfinite(fx)):
        try:
            with ev.mode(quad_scale=2):
                fx2 = float(F(jnp.asarray(x)))
        except Exception:
            fx2 = fx
        if abs(fx2 - fx) > PRECISION.grad_tol * (1.0 + abs(fx)):
            info["converged"] = False
            info["requad"] = (sign * fx, sign * fx2)

    # an inner selection's differentiable forward solve can land on a different
    # stationary point than the eager solver; one eager evaluation at the
    # solution is a cheap, decisive check (SEL-2)
    if (pb.nested and not pb.nested_constrained and method in GRADIENT_METHODS
            and method not in STOCHASTIC and np.isfinite(fx)):
        try:
            fe = float(F(jnp.asarray(x), tracing=False))
        except Exception:
            fe = fx
        if abs(fe - fx) > PRECISION.grad_tol * (1.0 + abs(fe)):
            info["converged"] = False
            info["inner_mismatch"] = (sign * fx, sign * fe)
            fx = fe              # report the honest (eager) objective
            objective = sign * fx
            if node.kind in ("min", "max"):
                value = jnp.asarray(objective)

    # second-order evidence at the solution (unconstrained smooth deterministic
    # problems up to the dense-Newton size): saddle / flat / strict verdict
    verdict, curv_note, curv_tried = None, "", False
    if (PRECISION.curvature     # the probe's differencing floors mean nothing in f32
            and method in GRADIENT_METHODS and method not in STOCHASTIC and not kinks
            and not pb.cons and info.get("converged") and np.isfinite(fx)
            and (0 < x0.size <= NEWTON_DENSE_MAX or info.get("hessian") is not None)):
        curv_tried = True
        try:
            verdict, curv_note = curvature_verdict(F, x, node.kind, H=info.get("hessian"))
        except Exception:
            verdict = None
    if verdict == "saddle":
        info["converged"] = False       # the gradient test passed, the point is still no optimum

    note = ("best point of a grid search, then refined locally" if method == "grid"
            else curv_note if verdict is not None
            else "local search; convexity is not checked, so this may be a local optimum")
    if distinct is not None and distinct > 1:
        note += (f"; the {len(starts)} starts reached {distinct} distinct solutions, "
                 "so the solution is not unique -- the reported one is the best found")
    if pb.nested and not pb.nested_constrained:
        note += "; gradients pass through inner selections by implicit differentiation"
    if method in STOCHASTIC:
        note = ("stochastic: fresh noise every step"
                + (f" and minibatches of {plan.batch}" if plan.batch else "")
                + "; objective and gradient norm are measured on "
                + (f"{plan.measure} sampled rows" if plan.measure else "the full data")
                + " with fixed noise")
    if (verdict is None and method in GRADIENT_METHODS and plan.seeds is None
            and ev.warm_start is None
            and len(groups) >= 2 and info.get("converged") and x0.size
            and bool(jnp.all(x0 == 0)) and bool(jnp.array_equal(jnp.asarray(x), x0))):
        note += ("; the zero start is a stationary point and the solver never left it -- when "
                 "unknowns multiply each other (U V) this is usually a saddle, not an optimum; "
                 "try seeds 0..9 or an explicit start (start x: v0 on the strategy line)")
    if info.get("requad"):
        a, b = info["requad"]
        note += (f"; the integral is under-resolved: the objective is {a:.6g} with the current "
                 f"quadrature but {b:.6g} with twice the points -- raise it with quad N "
                 "in the strategy")
    if info.get("inner_mismatch"):
        a, b = info["inner_mismatch"]
        note += (f"; the differentiable inner solve reaches {a:.6g} here but solving the inner "
                 f"selection eagerly gives {b:.6g} -- the forward solve followed a different "
                 "stationary point of the inner problem; the eager objective is reported")
    for g in groups:
        if g.kind != "fun":
            continue
        c = np.asarray(ev.store.values[g.slots[0].id])
        lead = float(np.max(np.abs(c))) + 1e-300
        start = 1 if getattr(g.obj, "out", None) else 0
        if any(float(np.max(np.abs(np.take(c, -1, axis=a2)))) > 1e-2 * lead
               for a2 in range(start, c.ndim)):
            note += (f"; the Chebyshev series for '{g.name}' is not resolved (its trailing "
                     f"coefficients are not small) -- raise disc {g.name}: cheb(...) and quad N")
    if "edge" in info:
        note += (f"; the best value is at the edge of the search grid ({info['edge']:g}), "
                 "so the optimum may lie outside it -- widen the grid with via grid(...)")
    steppy = sorted(set(kinks) & {"floor", "mod", "sign"})
    if steppy and method in GRADIENT_METHODS | {"lsq"}:
        note += (f"; the objective is piecewise constant in places ({', '.join(steppy)}), "
                 "where a zero gradient means nothing -- a gradient method cannot see "
                 "across the steps; use via nelder or via grid(...)")
    elif kinks and method in GRADIENT_METHODS | {"lsq"}:
        note += (f"; the objective is not smooth ({', '.join(kinks)}), so the gradient test of "
                 "convergence is unreliable -- check the solution directly")
    inner_red = node.body
    while isinstance(inner_red, Let):
        inner_red = inner_red.body
    if (isinstance(inner_red, N.Binder) and inner_red.kind in ("min", "max")
            and inner_red.kind != {"argmin": "min", "min": "min",
                                   "argmax": "max", "max": "max"}[node.kind]):
        # a direct minimax over a discrete index: every solver stalls on the
        # kinks where the active index switches; the epigraph form is smooth
        f_ = "f(x, j)" if inner_red.kind == "max" else "-f(x, j)"
        note += ("; the objective is an inner "
                 + inner_red.kind + " over an index -- solvers stall where the active index "
                 "switches; rewrite it in epigraph form, @[x, s] s st " + f_ + " <= s, "
                 "which the augmented Lagrangian handles cleanly")
    if bounds is not None:
        note += "; the simple bounds are enforced by L-BFGS-B projection"
    if not info.get("converged") and info.get("stop"):
        note += f"; stopped early: {info['stop']}"
    if info.get("infeasible"):
        note += ("; the constraints appear infeasible: the violation stays at "
                 f"{info['violation']:.2g} while the penalty grows")
    if not np.isfinite(objective):
        note += "; the objective is not finite -- it is probably unbounded or overflows float64"
    elif info.get("converged") is False:
        xn = float(np.linalg.norm(np.asarray(x, dtype=np.float64)))
        if xn >= 1e6 or abs(objective) >= 1e12:
            direction = "above" if node.kind in ("argmax", "max") else "below"
            note += (f"; the objective appears unbounded {direction}: the iterates ran away "
                     f"(|x| ~ {xn:.1g})")
    # machine-readable verdicts (feature request F3): the stop reason and the
    # curvature verdict as fields, so scripts need not parse the note
    curvature = verdict if verdict is not None else ("inconclusive" if curv_tried else None)
    if method in STOCHASTIC:
        reason = "budget"
    elif info.get("infeasible"):
        reason = "constraints"
    elif info.get("reason") == "search":
        # derivative-free: there is no gradient test to pass; the verdict is
        # the search finishing on a feasible, finite point
        reason = ("search" if info.get("converged")
                  else "constraints" if info["violation"] > PRECISION.viol_tol else "stalled")
    elif info.get("converged") or verdict == "saddle" or info.get("requad"):
        reason = "gradient"      # the first-order test passed (whatever came after it)
    else:
        stop = (info.get("stop") or "").lower()
        reason = ("iteration limit" if "iteration limit" in stop
                  else "stalled" if stop else None)

    # the selection's scope, with its where-definitions bound over the solved
    # values, so w.fn("psi") works without defining psi twice
    env3 = pb.env
    if isinstance(node.body, Let):
        env3 = pb.env.child()
        ev.bind_defs(env3, node.body.defs)
    return Witness(label=label, kind=node.kind, values=values, value=value, objective=objective,
                   violation=info["violation"], method=describe(method, plan),
                   iterations=info["iterations"], converged=info["converged"],
                   grad_norm=info.get("grad_norm"), starts=starts if len(starts) > 1 else [],
                   note=note, inner=inner, distinct=distinct, scope=(ev, env3),
                   reason=reason, curvature=curvature)


def solve_differentiable(ev, sel: Selection):
    """Solve an inner selection inside a function JAX is differentiating.

    The forward solve uses the method named on the selection (Newton by
    default; lbfgs runs a BFGS minimisation in JAX; adam/sgd unroll their
    steps), and the derivative with respect to everything the objective
    closes over comes from the implicit function theorem via
    jax.lax.custom_root. Assumes the inner problem is smooth and locally
    strongly convex at its solution.
    """
    label = sel.label or sel.node.kind
    if sel.witness is not None and _independent_of_trace(ev, sel):
        # the inner selection depends on nothing the outer solve is tracing:
        # its stored witness is a constant of the outer problem, and re-solving
        # it here would silently describe a different solution than the witness
        # every plain evaluation sees (SEL-21)
        return sel.witness.value
    plan = strategy_plan(ev, label, None)
    modes = {}
    if plan.samples:        # samples/quad on the via line hold here too, not
        modes["samples"] = plan.samples     # only on the non-traced path
    if plan.quad:
        modes["quad"] = plan.quad
    with ev.mode(**modes):
        return _solve_differentiable(ev, sel, plan, label)


def _independent_of_trace(ev, sel: Selection) -> bool:
    """Whether a solved inner selection can be treated as a constant: no slot
    it reaches is overridden by the outer trace, and every free name resolves
    to a plain concrete value (anything opaque -- a helper, a recurrence view,
    an unforced thunk -- disqualifies, conservatively)."""
    import jax.core
    from .evaluator import walk
    from .values import DataSet, Thunk
    try:
        if any(s.id in ev.overrides for s in ev.slots_in_env(sel.node, sel.env, exclude=set())):
            return False
        names = {n.id for n in walk(sel.node) if isinstance(n, N.Name)}
        for nm in sorted(names):
            e = sel.env
            while e is not None and nm not in e.vars:
                e = e.parent
            if e is None:
                continue
            v = e.vars[nm]
            if isinstance(v, Thunk):
                if v.cached is None:
                    return False
                v = v.cached[1]
            if isinstance(v, jax.core.Tracer):
                return False
            if not (isinstance(v, (int, float, complex, np.ndarray, jnp.ndarray, DataSet))
                    or jnp.isscalar(v)):
                return False
    except Exception:
        return False
    return True


def _solve_differentiable(ev, sel: Selection, plan: Plan, label: str):
    if plan.method in ("adam", "sgd", "rule"):
        return solve_unrolled(ev, sel, plan, label)
    if plan.method in FREE_METHODS | SADDLE_METHODS:
        raise SelError(f"'{label}' is solved via {plan.text or plan.method}, which has no "
                       f"derivative; an outer selection cannot differentiate through it -- "
                       f"name a smooth method on '{label}' (newton, lbfgs), or solve the "
                       f"outer selection via grid(...) or via nelder")
    pb = setup(ev, sel, Plan(), label)
    if any(g.kind in ("module", "params") for g in pb.groups):
        raise SelError(f"'{label}': differentiating through an inner selection over network "
                       "parameters is not supported yet")
    f = pb.F
    grad = jax.grad(f)
    n = pb.x0.size

    def min_norm(a, b):
        # the least-squares solution via SVD rather than jnp.linalg.lstsq:
        # lstsq also builds its residual (norm(...)**2, lax.integer_pow),
        # which has no transpose rule on some JAX versions and breaks
        # reverse mode through custom_root. Min-norm steps are exact on
        # nonsingular Hessians, and gauge-singular ones (softmax logits)
        # get no junk along null directions.
        u, s, vt = jnp.linalg.svd(a, full_matrices=False)
        tol = jnp.finfo(a.dtype).eps * max(a.shape) * s[0]
        s_inv = jnp.where(s > tol, 1.0 / s, 0.0)
        return vt.T @ (s_inv * (u.T @ b))

    def newton_solve(g, x):
        # stop when the residual is at the floor: custom_root never
        # differentiates the forward solve, and each step pays for a full
        # Jacobian (the report measured 629 s of one suite run spent here)
        def step(carry):
            z, k = carry
            return z - min_norm(jax.jacobian(g)(z), g(z)), k + 1

        def keep_going(carry):
            z, k = carry
            return (k < 30) & (jnp.linalg.norm(g(z)) > 1e-12 * (1.0 + jnp.linalg.norm(z)))

        return jax.lax.while_loop(keep_going, step, (x, 0))[0]

    def descent_solve(g, x, fun=None):
        # damped Newton on f itself, not just a root of its gradient: plain
        # Newton converges to any stationary point, so an outer selection
        # could differentiate through an inner MAXIMUM (SEL-2). Keep the
        # Newton direction only when it points downhill, otherwise fall back
        # to the gradient, and backtrack on f (Armijo), so the root custom_root
        # differentiates at is the same minimum the eager solver finds. A
        # while_loop stops at stationarity -- custom_root never differentiates
        # the forward solve, and well-behaved inner problems finish in a few
        # steps, not the full budget.
        fun = f if fun is None else fun
        ts = 2.0 ** -jnp.arange(14.0)

        def step(carry):
            z, _ = carry
            gz = g(z)
            d = min_norm(jax.jacobian(g)(z), gz)
            slope = jnp.vdot(gz, d)
            d = jnp.where(slope > 0, d, gz)
            slope = jnp.where(slope > 0, slope, jnp.vdot(gz, gz))
            fz = fun(z)
            cand = z - ts[:, None] * d
            fv = jax.vmap(fun)(cand)
            ok = fv <= fz - 1e-4 * ts * slope
            k = jnp.argmax(ok)                      # the first passing step size
            return jnp.where(jnp.any(ok), cand[k], z), carry[1] + 1

        def keep_going(carry):
            z, k = carry
            return (k < 40) & (jnp.linalg.norm(g(z)) > 1e-11 * (1.0 + jnp.abs(fun(z))))

        return jax.lax.while_loop(keep_going, step, (x, 0))[0]

    def bfgs_solve(g, x):
        # the forward solve for `via lbfgs`: BFGS in JAX (traceable); the
        # derivative still comes from tangent_solve, so only the root matters
        res = jax.scipy.optimize.minimize(f, x, method="BFGS",
                                          options={"maxiter": 500, "gtol": max(1e-12, PRECISION.gtol ** 1.2)})
        return res.x

    forward = bfgs_solve if plan.method in ("lbfgs", "bfgs") else descent_solve

    def tangent_solve(g, y):
        return min_norm(jax.jacobian(g)(y), y)

    if pb.cons:
        # equality constraints: solve the smooth KKT system
        #   [ grad f + A(x)^T lam ] = 0,   c(x) = 0
        # with Newton, and differentiate it with the implicit function theorem
        # via custom_root (the tangent solve is the KKT saddle system). (BUG-5)
        eq0, in0 = pb.RES(pb.x0)
        if in0.size:
            raise SelError(f"'{label}' has inequality constraints; differentiating through them "
                           "is not supported yet -- solve the outer selection via grid(...) or via nelder")
        m = eq0.size
        ceq = lambda x: pb.RES(x)[0]

        def kkt(z):
            x, lam = z[:n], z[n:]
            gL = jax.grad(f)(x) + jax.jacobian(ceq)(x).T @ lam
            return jnp.concatenate([gL, ceq(x)])

        z0 = jnp.concatenate([pb.x0, jnp.zeros(m)])

        def kkt_solve(gf, w0):
            # Newton on the KKT system alone lands on any stationary point,
            # a maximum as happily as the minimum (SEL-19): descend first on
            # an augmented Lagrangian ladder, then polish on the KKT system,
            # keeping the polish only when it stays in the same basin
            xx, lam = w0[:n], jnp.zeros(m)
            for rho in (10.0, 100.0, 1000.0):
                def phi(v, lam=lam, rho=rho):
                    r = ceq(v)
                    return f(v) + lam @ r + 0.5 * rho * jnp.sum(r * r)
                xx = descent_solve(jax.grad(phi), xx, fun=phi)
                lam = lam + rho * ceq(xx)
            za = jnp.concatenate([xx, lam])
            zp = newton_solve(gf, za)
            ok = (jnp.linalg.norm(gf(zp)) <= 1e-8 * (1.0 + jnp.linalg.norm(zp))) \
                & (f(zp[:n]) <= f(xx) + 1e-9 * (1.0 + jnp.abs(f(xx))))
            return jnp.where(ok, zp, za)

        x = jax.lax.custom_root(kkt, z0, kkt_solve, tangent_solve)[:n]
    else:
        x = jax.lax.custom_root(grad, pb.x0, forward, tangent_solve)
    if pb.node.kind in ("min", "max"):
        return pb.sign * f(x)
    parts = pb.unravel(x)
    picks = []
    for g, v in zip(pb.groups, parts):
        if g.kind == "fun":
            if not isinstance(g.obj, ChebFn):
                raise SelError(f"'{label}': differentiating through a selection over a "
                               "multi-variable function unknown is not supported yet")
            picks.append(ChebConst(g.name, v, g.obj.a, g.obj.b))
        else:
            picks.append(v)
    return picks[0] if len(picks) == 1 else tuple(picks)


def solve_unrolled(ev, sel: Selection, plan: Plan, label: str):
    """Inside a trace: a fixed number of Adam/SGD/step-rule steps (gradients
    flow through the unrolled steps)."""
    pb = setup(ev, sel, plan, label)
    if pb.cons:
        raise SelError(f"'{label}': constraints are not supported for unrolled inner solves")
    base = ev.noise_key(f"solver|{label}")
    zeros = jnp.zeros_like(pb.x0)

    if plan.method == "rule":
        if not plan.args:
            raise SelError(f"'{label}': rule takes the step function, e.g. "
                           f"{label} via rule(step) steps 100")
        step_fn = plan.args[0]
        nstate = rule_arity(step_fn, label)
        steps = int(plan.steps) if plan.steps else 100

        def body(t, carry):
            x, states = carry
            g = jax.grad(lambda z: pb.F(z, key=jax.random.fold_in(base, t)))(x)
            nx, ns = rule_apply(ev, step_fn, nstate, label, pb.unravel(x), pb.unravel(g),
                                tuple(pb.unravel(s) for s in states))
            flat = lambda leaves: jnp.concatenate([jnp.ravel(v) for v in leaves])
            return flat(nx), tuple(flat(s) for s in ns)

        x, _ = jax.lax.fori_loop(0, steps, body,
                                 (pb.x0, tuple(zeros for _ in range(nstate))))
    else:
        lr = float(plan.args[0]) if plan.args else 1e-2
        steps = int(plan.args[1]) if len(plan.args) > 1 else 100
        rule = plan.method
        b1, b2, eps = 0.9, 0.999, 1e-8

        def body(t, carry):
            x, m, v = carry
            g = jax.grad(lambda z: pb.F(z, key=jax.random.fold_in(base, t)))(x)
            if rule == "sgd":
                m = 0.9 * m + g
                return x - lr * m, m, v
            m, v = b1 * m + (1 - b1) * g, b2 * v + (1 - b2) * g * g
            tt = t + 1.0
            return x - lr * (m / (1 - b1 ** tt)) / (jnp.sqrt(v / (1 - b2 ** tt)) + eps), m, v

        x, _, _ = jax.lax.fori_loop(0, steps, body, (pb.x0, zeros, zeros))
    if pb.node.kind in ("min", "max"):
        return pb.sign * pb.F(x)
    parts = pb.unravel(x)
    picks = [ChebConst(g.name, v, g.obj.a, g.obj.b) if g.kind == "fun" and isinstance(g.obj, ChebFn)
             else v for g, v in zip(pb.groups, parts)]
    return picks[0] if len(picks) == 1 else tuple(picks)


class BoundFn:
    """A solved function variable, callable from Python."""

    def __init__(self, ev, fn: Fn):
        self.ev, self.fn = ev, fn

    def __call__(self, *ts):
        return np.asarray(self.fn.call(self.ev, tuple(jnp.asarray(t, dtype=jnp.float64)
                                                      for t in ts)))

    def derivative(self, t, order: int = 1):
        from .values import DerivFn
        f = self.fn
        for _ in range(order):
            f = DerivFn(f)
        return np.asarray(f.call(self.ev, (jnp.asarray(t, dtype=jnp.float64),)))

    @property
    def coefficients(self):
        """The raw basis coefficients, in the shape run(start={...}) accepts,
        so one solve can stage the next: run(name, via=..., start={"u": w["u"].coefficients})."""
        return np.asarray(self.ev.read(self.fn.slot))

    def __repr__(self) -> str:
        return repr(self.fn)


def describe(method: str, plan: Plan) -> str:
    if plan.text and plan.method == method:
        return plan.text
    return method + (" (default)" if plan.method is None else "")


# ---------------------------------------------------------------- constrained optimisation

def constrained(method: str, F, RES, Rval, x0, args, keyed: bool = False, seed: int = 0,
                warmup=None, decay=None, inner=None, bounds=None):
    """Augmented Lagrangian around a smooth inner solver (`inner` overrides the
    named one: a step rule built by make_rule_solver). `bounds` (lo, hi arrays)
    are the problem's simple-bound constraints: the inner L-BFGS-B enforces
    them by projection, so their residual rows never activate and the final
    gradient check is the projected one."""
    inner = inner or {"newton": newton, "lbfgs": lbfgs, "adam": adam, "sgd": sgd}[method]
    extra = {"keyed": True, "seed": seed, "warmup": warmup, "decay": decay} if keyed else {}
    if bounds is not None:
        extra["bounds"] = list(zip(bounds[0], bounds[1]))
        x0 = jnp.clip(jnp.asarray(x0, dtype=jnp.float64), bounds[0], bounds[1])
    eq0, in0 = Rval(x0)
    if eq0.size == 0 and in0.size == 0:
        fun = (lambda z, k: F(z, key=k)) if keyed else (lambda z: F(z))
        x, info = inner(fun, x0, *args, **extra)
        info["violation"] = 0.0
        return x, info

    def penalty(val, eq, ineq, lam, mu, rho):
        val = val + lam @ eq + 0.5 * rho * (eq @ eq)
        return val + (jnp.sum(jnp.maximum(0.0, mu + rho * ineq) ** 2) - jnp.sum(mu ** 2)) / (2 * rho)

    # the subproblem is solved per-unit when the objective is clearly out of
    # scale: one priced in dollars (a cost gradient of ~50 against constraint
    # rows of ~1) would otherwise drown the penalty in the inner solver's
    # relative tolerances, stall the violation around 1e-3, and get a feasible
    # program called infeasible. The scale follows the iterate (recomputed
    # each outer round, multipliers carried along), and the verdict and the
    # reported gradient are judged in the problem's own units -- never on the
    # scaled subproblem, which almost any point would pass from a far start.
    gradF = maybe_jit(jax.grad(F)) if not keyed else None

    def unit_scale(z):
        """An exact power of two past a clear threshold, else 1.0, so a
        well-scaled program's arithmetic is untouched (float32 verdicts are
        marginal enough that a needless 1/6 flips them across platforms)."""
        try:
            m = max(abs(float(F(z))), float(jnp.max(jnp.abs(gradF(jnp.asarray(z))))))
            if np.isfinite(m) and m > 32.0:
                return float(2.0 ** -np.ceil(np.log2(m)))
        except Exception:
            pass
        return 1.0

    scale = unit_scale(x0) if not keyed else 1.0
    rescaled = scale != 1.0        # whether the per-unit scaling ever engaged

    if keyed:
        def L(z, k, lam, mu, rho):
            eq, ineq = RES(z, key=k)
            return penalty(F(z, key=k), eq, ineq, lam, mu, rho)
        compiled = inner.prepare(L, keyed=True)
    else:
        def L(z, lam, mu, rho, sc):
            eq, ineq = RES(z)
            return penalty(sc * F(z), eq, ineq, lam, mu, rho)
        compiled = inner.prepare(L)
    lam, mu, rho = jnp.zeros(eq0.size), jnp.zeros(in0.size), 10.0
    x, total, prev, info = x0, 0, np.inf, {}
    for _ in range(25):
        params = (lam, mu, jnp.asarray(rho)) if keyed else \
            (lam, mu, jnp.asarray(rho), jnp.asarray(scale))
        x, info = inner(L, x, *args, params=params, compiled=compiled, **extra)
        total += info["iterations"]
        eq, ineq = Rval(x)
        viol = float(max(jnp.max(jnp.abs(eq), initial=0.0), jnp.max(ineq, initial=0.0)))
        lam = lam + rho * eq
        mu = jnp.maximum(0.0, mu + rho * ineq)
        if viol < PRECISION.al_stop:
            break
        if viol > 0.25 * prev:
            rho *= 10.0
        prev = viol
        if not keyed:
            # a start far from the solution leaves the first scale far too
            # small once the iterate has moved (SEL-16): recompute it where
            # the solve now stands, carrying the multipliers to the new units
            s2 = unit_scale(x)
            if s2 != scale:
                lam, mu, scale = lam * (s2 / scale), mu * (s2 / scale), s2
                rescaled = True
    info["iterations"] = total
    info["violation"] = max(viol, 0.0)
    if not keyed:
        # polish: the loop breaks on feasibility right after a multiplier step
        # the last inner solve never saw, so its gradient norm measures that
        # lag, not distance from the optimum. One warm-started solve under the
        # final multipliers settles the verdict (and it is the verdict's solve:
        # its gradient is projected at any bounds by the inner method itself).
        # The multipliers now carry the constraints, so the penalty's stiffness
        # has done its work: polish at the initial rho, whose mild conditioning
        # lets the line search actually reach stationarity. From a far start
        # the objective's size falls by orders of magnitude as the iterate
        # descends, so the polish repeats under a freshly judged scale until
        # the scale is self-consistent (SEL-16); a well-scaled solve passes
        # through here exactly once, arithmetic untouched.
        for _ in range(8):
            s2 = unit_scale(x)
            if s2 != scale:
                lam, mu, scale = lam * (s2 / scale), mu * (s2 / scale), s2
                rescaled = True
            x, polish = inner(L, x, *args,
                              params=(lam, mu, jnp.asarray(10.0), jnp.asarray(scale)),
                              compiled=compiled, **extra)
            eq, ineq = Rval(x)
            settled = unit_scale(x) == scale
            if settled and (polish["converged"]
                            or grad_converged(polish["grad_norm"] / scale, float(F(x)))
                            or scale == 1.0):
                # a well-scaled solve passes through exactly once, untouched
                break
            # not there yet: carry the multipliers forward at the mild rho
            # and go round again under a freshly judged scale
            lam = lam + 10.0 * eq
            mu = jnp.maximum(0.0, mu + 10.0 * ineq)
            total += polish["iterations"]
        eq, ineq = Rval(x)
        viol = float(max(jnp.max(jnp.abs(eq), initial=0.0), jnp.max(ineq, initial=0.0)))
        if rescaled and viol > PRECISION.viol_tol:
            # the polish rounds chased stationarity across a long descent and
            # let feasibility drift: restore it with escalating-rho multiplier
            # rounds at the settled scale, then take one last mild polish for
            # the verdict's gradient
            rho2, prev2 = 10.0, viol
            for _ in range(12):
                x, polish = inner(L, x, *args,
                                  params=(lam, mu, jnp.asarray(rho2), jnp.asarray(scale)),
                                  compiled=compiled, **extra)
                total += polish["iterations"]
                eq, ineq = Rval(x)
                viol = float(max(jnp.max(jnp.abs(eq), initial=0.0), jnp.max(ineq, initial=0.0)))
                lam = lam + rho2 * eq
                mu = jnp.maximum(0.0, mu + rho2 * ineq)
                if viol < PRECISION.al_stop:
                    break
                if viol > 0.25 * prev2:
                    rho2 *= 10.0
                prev2 = viol
            x, polish = inner(L, x, *args,
                              params=(lam, mu, jnp.asarray(10.0), jnp.asarray(scale)),
                              compiled=compiled, **extra)
            eq, ineq = Rval(x)
        if rescaled:
            # the inner solves ran per-unit, but the verdict and the reported
            # gradient are in the problem's own units: the unscaled Lagrangian
            # gradient is the scaled one divided by the scale (SEL-16: judging
            # the scaled problem lets almost any point pass from a far start)
            gn = polish["grad_norm"] / scale
            viol = float(max(jnp.max(jnp.abs(eq), initial=0.0), jnp.max(ineq, initial=0.0)))
            polish["grad_norm"] = gn
            polish["converged"] = grad_converged(gn, float(F(x))) and viol <= PRECISION.viol_tol
            if polish["converged"]:
                polish.pop("stop", None)
        elif not polish["converged"]:
            # the inner method may hold itself to a stricter bar (newton's
            # deep tolerance); the witness's verdict is the standard one
            polish["converged"] = grad_converged(polish["grad_norm"], float(F(x)))
            if polish["converged"]:
                polish.pop("stop", None)
        info = polish
        info["iterations"] = total + polish["iterations"]
        viol = float(max(jnp.max(jnp.abs(eq), initial=0.0), jnp.max(ineq, initial=0.0)))
        info["violation"] = max(viol, 0.0)
    if viol > PRECISION.viol_tol and rho >= 1e6:
        # the violation stayed bounded away from zero while the penalty ran up
        info["infeasible"] = True
        info["converged"] = False
    return x, info


NEWTON_DENSE_MAX = 400     # above this, Newton goes matrix-free (CG on Hessian-vector products)


HESSIAN_BLOCK = 8          # forward tangents per block when assembling a dense Hessian


def _hessian_blocks(g, x, block: int = HESSIAN_BLOCK):
    """Dense Hessian from forward tangents in blocks.

    jax.hessian pushes all n tangents at once, which multiplies every
    intermediate of the objective (a 32^3-point quadrature, say) by n -- the
    79 GB failure mode. One tangent at a time is memory-safe but repeats the
    shared primal/reverse work n times. Blocks share that work within a vmap
    while capping memory at `block` tangents."""
    n = x.size
    nb = -(-n // block)
    pad = nb * block - n
    T = jnp.concatenate([jnp.eye(n), jnp.zeros((pad, n))]) if pad else jnp.eye(n)
    blk = lambda V: jax.vmap(lambda v: jax.jvp(g, (x,), (v,))[1])(V)
    H = jax.lax.map(blk, T.reshape(nb, block, n)).reshape(nb * block, n)
    return H[:n]


def _hessian_fn(fun):
    """A dense Hessian with bounded peak memory (see _hessian_blocks)."""
    def H(x, *params):
        g = lambda z: jax.grad(fun)(z, *params)
        if x.size <= 64:
            return jax.jacfwd(g)(x)
        return _hessian_blocks(g, x)
    return H


def _prepare_newton(fun):
    return (maybe_jit(fun), maybe_jit(jax.grad(fun)), maybe_jit(_hessian_fn(fun)))


def newton(fun, x0, max_iter: int = 100, params=(), compiled=None):
    """Damped Newton with backtracking. Exact in one step on quadratics.

    Above NEWTON_DENSE_MAX unknowns the step is solved matrix-free by
    conjugate gradients on Hessian-vector products instead of a dense solve."""
    fj, gj, Hj = compiled or _prepare_newton(fun)
    f = lambda z: fj(z, *params)
    g = lambda z: gj(z, *params)
    H = lambda z: Hj(z, *params)
    x = jnp.asarray(x0, dtype=jnp.float64)
    big = x.size > NEWTON_DENSE_MAX
    hvp = maybe_jit(lambda z, v: jax.jvp(lambda w: gj(w, *params), (z,), (v,))[1]) if big else None
    Hconst = None
    if big:
        # constant-Hessian probe: a quadratic assembles H once, column by
        # column (bounded memory: one HVP at a time), and then every step is
        # an exact dense solve instead of an inexact CG run
        try:
            key = jax.random.PRNGKey(0)
            vp = jax.random.normal(key, x.shape)
            a = hvp(x, vp)
            b2 = hvp(x + jax.random.normal(jax.random.fold_in(key, 1), x.shape), vp)
            scale = float(jnp.max(jnp.abs(a))) + 1e-12
            if bool(jnp.all(jnp.isfinite(a))) and bool(jnp.all(jnp.isfinite(b2))) \
                    and float(jnp.max(jnp.abs(a - b2))) <= 1e-9 * scale:
                Hconst = _hessian_blocks(lambda z: gj(z, *params), x)
        except Exception:
            Hconst = None
    fx = f(x)
    reg, it, converged, gn = 0.0, 0, False, float("nan")
    for it in range(1, max_iter + 1):
        gx = g(x)
        gn = float(jnp.linalg.norm(gx))
        if not np.isfinite(gn):
            break
        if grad_converged(gn, float(fx), PRECISION.deep_tol):
            converged = True
            break
        Hx = Hconst if Hconst is not None else (None if big else H(x))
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
            fn = f(x + t * p)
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
            gn = float(jnp.linalg.norm(g(x)))
            converged = grad_converged(gn, float(fx))
            break
    if not converged and np.isfinite(gn):
        # the iteration budget ran out chasing the deep tolerance: the witness's
        # verdict is the standard one, like the line-search exits above, judged
        # at the point actually returned (gn was measured before the last step)
        gn = float(jnp.linalg.norm(g(x)))
        converged = grad_converged(gn, float(fx))
    info = {"iterations": it, "converged": converged, "grad_norm": gn}
    if Hconst is not None:
        info["hessian"] = np.asarray(Hconst)   # constant, so exact at the solution too
    return x, info


def _prepare_lbfgs(fun):
    return maybe_jit(jax.value_and_grad(fun))


def grad_converged(gn: float, fx: float, tol: float | None = None) -> bool:
    """Is this gradient norm small enough to call the point stationary?

    Relative to the objective's size, but capped: when |f| has run off to huge
    values (an unbounded objective stopped by a step-size or ftol limit), a
    tolerance proportional to |f| would call any gradient small. Tolerances,
    floor and cap come from PRECISION, so under SEL_F32=1 the judgement is a
    float32 judgement."""
    tol = PRECISION.grad_tol if tol is None else tol
    return (np.isfinite(gn) and np.isfinite(fx)
            and gn <= max(PRECISION.floor, min(tol * (1.0 + abs(fx)), PRECISION.cap)))


def lbfgs(fun, x0, maxiter: int = 5000, params=(), compiled=None, bounds=None):
    vg = compiled or _prepare_lbfgs(fun)

    cliff = [None]
    best = [np.inf, None]

    def fg(z):
        v, gr = vg(jnp.asarray(z), *params)
        v = float(v)
        gr = np.asarray(gr, dtype=np.float64)
        if not np.isfinite(v) or not np.all(np.isfinite(gr)):
            # a domain cliff (log or logdet outside its cone, an overflow) is
            # never an improvement -- but it must be reported as a LARGE
            # FINITE value: scipy's Fortran line search interpolates with the
            # number it is given, and an inf poisons that arithmetic so badly
            # it aborts at the starting point instead of backtracking
            big = 1e12 if cliff[0] is None else cliff[0]
            return big, np.zeros_like(gr)
        if cliff[0] is None:
            cliff[0] = 10.0 * abs(v) + 1e3
        if v < best[0]:
            best[0], best[1] = v, np.array(z, dtype=np.float64)
        return v, gr

    res = so.minimize(fg, np.asarray(x0, dtype=np.float64), jac=True, method="L-BFGS-B",
                      bounds=bounds,
                      options={"maxiter": int(maxiter), "maxcor": 30,
                               "gtol": PRECISION.gtol, "ftol": PRECISION.ftol})
    x = np.asarray(res.x, dtype=np.float64)
    # the cliff value above is finite and flat, so scipy can stop ON the
    # cliff and report a zero gradient there; a point whose true value is
    # not finite is never returned and never certified
    raw = float(vg(jnp.asarray(np.where(np.isfinite(x), x, 0.0)), *params)[0]) \
        if np.all(np.isfinite(x)) else np.nan
    on_cliff = not np.isfinite(raw)
    if on_cliff and best[1] is not None:
        x, on_cliff = best[1], False
    fx, g = fg(x)
    if on_cliff:
        info = {"iterations": int(res.nit), "converged": False,
                "grad_norm": float("nan"),
                "stop": "the objective is not finite at the final point"}
        return jnp.asarray(x), info
    if bounds is not None:       # at an active bound only the projected gradient must vanish
        lo = np.array([-np.inf if b[0] is None else b[0] for b in bounds])
        hi = np.array([np.inf if b[1] is None else b[1] for b in bounds])
        g = x - np.clip(x - g, lo, hi)
    gn = float(np.linalg.norm(g))
    # scipy's `success` also covers ftol / step-size stops far from stationarity;
    # "converged" here is strictly a statement about the gradient (BUG-4)
    converged = grad_converged(gn, fx)
    info = {"iterations": int(res.nit), "converged": converged, "grad_norm": gn}
    if not converged:
        msg = res.message if isinstance(res.message, str) else res.message.decode(errors="replace")
        msg = msg.upper()
        info["stop"] = ("line-search step-size limit reached" if "ABNORMAL" in msg
                        else "the objective stopped decreasing before the gradient became small"
                        if "REDUCTION OF F" in msg
                        else "iteration limit reached" if ("ITERATIONS" in msg or "EXCEEDS LIMIT" in msg)
                        else msg.strip().lower())
    return jnp.asarray(x), info   # x, not res.x: scipy's point may sit on the cliff


def scheduled_lr(lr, t, wu, cosw, total):
    """Warmup then cosine decay, inside the trace so compiled code matches exactly."""
    f = jnp.where(wu > 0, jnp.minimum(t / jnp.maximum(wu, 1.0), 1.0), 1.0)
    prog = jnp.maximum(t - wu, 0.0) / jnp.maximum(total - wu, 1.0)
    return lr * f * jnp.where(cosw > 0, 0.5 * (1.0 + jnp.cos(jnp.pi * prog)), 1.0)


def _prepare_first_order(fun, keyed: bool = False, rule: str = "adam"):
    vg = jax.value_and_grad(fun)
    b1, b2, eps = 0.9, 0.999, 1e-8

    @jax.jit
    def step(x, m, v, t, lr, wu, cosw, total, key, *params):
        args = ((key,) if keyed else ()) + params
        _, gr = vg(x, *args)
        lr = scheduled_lr(lr, t, wu, cosw, total)
        if rule == "sgd":                                   # SGD with momentum
            m = 0.9 * m + gr
            return x - lr * m, m, v
        m = b1 * m + (1 - b1) * gr
        v = b2 * v + (1 - b2) * gr * gr
        mh, vh = m / (1 - b1 ** t), v / (1 - b2 ** t)
        return x - lr * mh / (jnp.sqrt(vh) + eps), m, v

    return step


def _first_order(rule, fun, x0, lr, steps, params, compiled, keyed, seed, warmup, decay):
    step = compiled or _prepare_first_order(fun, keyed, rule)
    x = jnp.asarray(x0, dtype=jnp.float64)
    m = v = jnp.zeros_like(x)
    base = jax.random.PRNGKey(seed)
    wu, cosw = float(warmup or 0), 1.0 if decay == "cosine" else 0.0
    for t in range(1, int(steps) + 1):
        x, m, v = step(x, m, v, float(t), float(lr), wu, cosw, float(steps),
                       jax.random.fold_in(base, t), *params)
    if keyed:       # the caller measures the full-batch gradient
        return x, {"iterations": int(steps), "converged": False, "grad_norm": None}
    fx, gr = maybe_jit(jax.value_and_grad(fun))(x, *params)
    gn = float(jnp.linalg.norm(gr))
    return x, {"iterations": int(steps), "converged": grad_converged(gn, float(fx), PRECISION.loose_tol),
               "grad_norm": gn}


def adam(fun, x0, lr: float = 1e-2, steps: int = 2000, params=(), compiled=None,
         keyed: bool = False, seed: int = 0, warmup=None, decay=None):
    return _first_order("adam", fun, x0, lr, steps, params, compiled, keyed, seed, warmup, decay)


def sgd(fun, x0, lr: float = 1e-2, steps: int = 2000, params=(), compiled=None,
        keyed: bool = False, seed: int = 0, warmup=None, decay=None):
    return _first_order("sgd", fun, x0, lr, steps, params, compiled, keyed, seed, warmup, decay)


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

        @jax.jit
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
        x = jnp.asarray(x0, dtype=jnp.float64)
        states = tuple(jnp.zeros_like(x) for _ in range(nstate))
        base = jax.random.PRNGKey(seed)
        for t in range(1, int(steps) + 1):
            x, states = step(x, states, jax.random.fold_in(base, t), *params)
        if keyed:       # the caller measures the full-batch gradient
            return x, {"iterations": int(steps), "converged": False, "grad_norm": None}
        fx, gr = maybe_jit(jax.value_and_grad(fun))(x, *params)
        gn = float(jnp.linalg.norm(gr))
        return x, {"iterations": int(steps), "converged": grad_converged(gn, float(fx), PRECISION.loose_tol),
                   "grad_norm": gn}

    solver.prepare = prepare
    return solver


# ---------------------------------------------------------------- derivative-free

def derivative_free(method: str, Fc, Rc, x0, args, positive: bool = False):
    def penalised(x):
        eq, ineq = Rc(x)
        viol = np.concatenate([np.abs(eq), np.maximum(ineq, 0.0)]) if (eq.size or ineq.size) else np.zeros(0)
        score = Fc(x) + 1e6 * float(np.sum(viol ** 2))
        # a NaN score must lose to every finite one, or argmin picks it
        return score if np.isfinite(score) else np.inf

    def violation(x):
        eq, ineq = Rc(x)
        parts = [np.abs(eq), np.maximum(ineq, 0.0)]
        return float(max((p.max() for p in parts if p.size), default=0.0))

    evals = 0
    if method == "grid":
        if x0.size != 1:
            raise SelError("grid search works on one scalar variable; use via nelder")
        if args:
            values = np.asarray(args[0], dtype=np.float64).ravel()
        else:
            values = np.logspace(-6, 3, 46) if positive else np.linspace(-10, 10, 81)
        scores = [penalised(np.array([v])) for v in values]
        evals += len(values)
        k = int(np.argmin(scores))
        x = np.array([values[k]])
        # refine between the neighbouring grid points
        lo = values[max(k - 1, 0)]
        hi = values[min(k + 1, len(values) - 1)]
        if hi > lo:
            res = so.minimize_scalar(lambda v: penalised(np.array([v])), bounds=(lo, hi),
                                     method="bounded", options={"xatol": 1e-10 * (1 + abs(x[0]))})
            evals += int(res.nfev)
            if res.fun <= scores[k]:
                x = np.array([res.x])
        viol = violation(x)
        # the search itself always finishes; "converged" must still mean a
        # feasible point with a finite score, or an infeasible problem and a
        # NaN objective would both be reported as solved
        ok = viol <= PRECISION.viol_tol and np.isfinite(penalised(x))
        info = {"iterations": evals, "converged": ok, "grad_norm": None, "violation": viol,
                "reason": "search"}
        if not ok:
            info["stop"] = ("constraint violation" if viol > PRECISION.viol_tol
                            else "no finite objective on the grid")
        if k in (0, len(values) - 1):
            info["edge"] = float(values[k])
        return jnp.asarray(x), info

    res = so.minimize(penalised, x0, method="Nelder-Mead",
                      options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000, "maxfev": 40000})
    viol = violation(res.x)
    ok = bool(res.success) and viol <= PRECISION.viol_tol and np.isfinite(res.fun)
    info = {"iterations": int(res.nit), "converged": ok, "grad_norm": None, "violation": viol,
            "reason": "search"}
    if ok != bool(res.success) or not ok:
        info["stop"] = ("constraint violation" if viol > PRECISION.viol_tol else res.message)
    return jnp.asarray(res.x), info


newton.prepare = _prepare_newton
lbfgs.prepare = _prepare_lbfgs
adam.prepare = lambda fun, keyed=False: _prepare_first_order(fun, keyed, "adam")
sgd.prepare = lambda fun, keyed=False: _prepare_first_order(fun, keyed, "sgd")
