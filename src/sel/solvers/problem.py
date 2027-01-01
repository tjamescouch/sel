"""Decision variables and constraints: a selection becomes a Problem."""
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
from .plan import Plan, SELECTING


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


def call_bodies(ev, body, env, every_call: bool = False) -> list:
    """(tree, env) pairs: the body itself, then the bodies of the program-
    defined functions it calls, followed transitively (the seen set bounds the
    walk, so there is no depth limit to fall off -- SEL-23). The solver's
    syntax scans -- integrals, domains, kinks -- iterate over these, so moving
    an expression into a helper changes nothing (SEL-11). A call's evaluable
    arguments are bound to the helper's parameters, so a bound passed as an
    argument (J(u, 10)) can still be read (SEL-23).

    `every_call` gives a body for each call, not one for each function:
    fid(w, X, y) + fid(w, U, v) has two, with different arguments (F151). A
    function is then not entered again from inside itself."""
    out, seen, seen_names = [(body, env)], set(), set()
    inside = {id(env): frozenset()}     # env -> the functions entered to get there
    frontier = out
    while frontier:
        nxt = []
        for tree, e in frontier:
            if e is None:
                continue
            for n in walk(tree):
                # a bare name can hide a definition's whole body (s = int[...]
                # referenced as s), so the syntax scans must read through it the
                # way they read through helper calls; the thunk carries its Def
                if isinstance(n, N.Name) and (every_call or n.id not in seen_names):
                    seen_names.add(n.id)
                    v, e2 = None, e
                    while e2 is not None:
                        if n.id in e2.vars:
                            v = e2.vars[n.id]
                            break
                        e2 = e2.parent
                    if every_call:      # one helper's local name per call of it
                        if (n.id, id(e2)) in seen_names:
                            continue
                        seen_names.add((n.id, id(e2)))
                    node = v.node if isinstance(v, Thunk) else None
                    if node is not None:
                        for d in (node if isinstance(node, tuple) else (node,)):
                            nxt.append((push_where(d.body, d.where), e))
                    continue
                fn = getattr(n, "fn", None)
                if not (isinstance(n, (N.App, N.Call)) and isinstance(fn, N.Name)):
                    continue
                entered = inside.get(id(e), frozenset())
                if fn.id in (entered if every_call else seen):
                    continue
                seen.add(fn.id)
                try:
                    v = ev.lookup(e, fn.id) if ev is not None and e.has(fn.id) else None
                except Exception:
                    v = None
                if isinstance(v, Closure):
                    henv = v.env
                    bound = {}
                    given = n.args if isinstance(n, N.Call) else (n.arg,)
                    for p, a in zip(v.params, given):
                        try:
                            av = ev.value(ev.eval(a, e))
                            if not poison(av) and not isinstance(av, jax.core.Tracer):
                                bound[p] = av
                        except Exception:
                            continue
                    if bound or every_call:
                        henv = henv.child(bound)
                    inside[id(henv)] = entered | {fn.id}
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


def _checked_domain(lo: float, hi: float, where: str) -> tuple[float, float]:
    """A Chebyshev unknown needs a finite interval with lo < hi. A reversed
    integral is a signed integral; it is not a function domain."""
    if not (np.isfinite(lo) and np.isfinite(hi)):
        raise SelError(f"the domain from {where} must be finite, got {lo}..{hi}")
    if not lo < hi:
        raise SelError(f"the domain from {where} is empty: {lo}..{hi}")
    return lo, hi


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
                    return _checked_domain(float(np.asarray(r.lo)), float(np.asarray(r.hi)), src(n))
    if saw is not None:
        # an integral exists but its range cannot be read here: refusing beats
        # silently fitting the unknown on [-1, 1] and never converging (SEL-23)
        raise SelError(f"cannot read the integration range in {src(saw)} to give the function "
                       f"unknown its domain: write the range where it can be evaluated, "
                       f"e.g. int[t: 0..10]")
    # no integral anywhere (helpers included): the unknown is evaluated only at
    # sampled points, so it lives on the Chebyshev native interval
    return -1.0, 1.0


def typed_domains(ev, name, arg, env):
    """Domains written in the unknown's own type, u: 0..1 -> R; None when it says R."""
    items = arg.items if isinstance(arg, N.TTuple) else (arg,)
    given = [N.is_range(i) for i in items]
    if not any(given):
        return None
    if not all(given):
        raise SelError(f"'{name}': give every variable a range or none, e.g. (0..1, 0..1) -> R")
    out = []
    for i in items:
        r = ev.eval(i, env)
        out.append((float(np.asarray(r.lo)), float(np.asarray(r.hi))))
        if not out[-1][0] < out[-1][1]:
            raise SelError(f"'{name}': the domain {src(i)} is empty")
    return out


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
                    return [_checked_domain(float(np.asarray(r.lo)), float(np.asarray(r.hi)), src(n))
                            for r in rs]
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
    A name takes the axis of the argument it is written in -- y in u(0, y) = 0
    runs over the second one -- and names never written that way pair with the
    remaining axes in sorted order."""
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
    axis = {}
    for e in walk(body):
        if (isinstance(e, N.Call) and len(e.args) == len(domains)
                and any(isinstance(n, N.Name) and n.id == fun.name for n in walk(e.fn))):
            for k, arg in enumerate(e.args):
                if isinstance(arg, N.Name) and arg.id in names and k not in axis.values():
                    axis.setdefault(arg.id, k)
    left = [k for k in range(len(domains)) if k not in axis.values()]
    for n in names:
        if n not in axis:
            axis[n] = left.pop(0)
    domains = [domains[axis[n]] for n in names]
    ns = [ns[axis[n]] if axis[n] < len(ns) else 12 for n in names]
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
                typed = typed_domains(ev, b.name, b.type.arg, env)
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
                    domains = typed or (find_domain_n(ev, node, env, d) if d >= 2
                                        else [find_domain(ev, node, env)])
                    f = ChebNFn(b.name, slot, domains, out=out)
                else:
                    lo, hi = typed[0] if typed else find_domain(ev, node, env)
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


def _fun_start(ev, fn_obj, val, name, label):
    """A function value given as a start for a function unknown
    (start u: g on a via line, or run(start={"u": program.fn})): sample
    it at the discretisation's Chebyshev-Gauss nodes and transform to
    series coefficients, so a program can carry its own seed the way
    elastica carries its data."""
    import numpy as np

    from ..values import ChebFn, ChebNFn

    def nodes(n, a, b):
        x = np.cos(np.pi * (np.arange(n) + 0.5) / n)
        return 0.5 * (a + b) + 0.5 * (b - a) * x

    def transform(vals):
        # values at the Gauss nodes -> Chebyshev coefficients, axis 0
        n = vals.shape[0]
        k = np.arange(n)
        C = np.cos(np.pi * np.outer(np.arange(n), k + 0.5) / n)
        c = (2.0 / n) * np.tensordot(C, vals, axes=(1, 0))
        c[0] *= 0.5
        return c

    def sample(grids):
        # point by point, always: the function was written for scalars,
        # and feeding it whole grids re-reads juxtaposition as a matrix
        # product -- right shape, wrong values, silently (F71)
        mesh = np.meshgrid(*grids, indexing="ij")
        out = np.empty(mesh[0].shape)
        for idx in np.ndindex(*mesh[0].shape):
            args = tuple(jnp.asarray(m[idx]) for m in mesh)
            out[idx] = float(ev.value(val.call(ev, args)))
        return out

    if isinstance(fn_obj, ChebFn):
        n = fn_obj.slot.shape[0]
        c = transform(sample([nodes(n, fn_obj.a, fn_obj.b)]))
        return c
    if isinstance(fn_obj, ChebNFn):
        if fn_obj.out is not None:
            raise SelError(f"'{label}': a function start for the vector-valued "
                           f"'{name}' is not supported; give its coefficients")
        shape = fn_obj.slot.shape
        vals = sample([nodes(n, a, b)
                       for n, (a, b) in zip(shape, fn_obj.domains)])
        c = vals
        for ax in range(len(shape)):
            c = np.moveaxis(transform(np.moveaxis(c, ax, 0)), 0, ax)
        return c
    raise SelError(f"'{label}': '{name}' is not a Chebyshev-discretised "
                   "function; give its start as an array")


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
        if g.kind == "fun" and hasattr(val, "call") and g.obj is not None:
            val = _fun_start(ev, g.obj, val, g.name, label)
        _set_start(ev, g.slots[0], g.name, val, label)
    return deferred


def check_disc(groups: list, plan: Plan, label: str):
    """Every `disc u: cheb(n)` must name a function this selection chooses;
    one that names anything else would change nothing."""
    funs = sorted(g.name for g in groups if g.kind == "fun")
    for name in plan.disc:
        if name not in funs:
            raise SelError(f"'{label}' has no function '{name}' to discretise; its functions are: "
                           + (", ".join(funs) or "none"))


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


def flatten(values):
    """(one flat float vector, the function that splits one back), as
    ravel_pytree gives them, but done on the host for concrete values: each
    eager jnp concatenate, split and reshape is a compile of its own, and a
    cold start pays for every one. A traced vector is split with jnp, and
    traced values (a nested selection's) go through ravel_pytree."""
    if any(isinstance(v, jax.core.Tracer) for v in values):
        return ravel_pytree([jnp.asarray(v, dtype=jnp.float64) for v in values])
    shapes = [np.shape(v) for v in values]
    sizes = [int(np.prod(sh, dtype=np.int64)) for sh in shapes]
    ends = np.cumsum(sizes).tolist()
    x0 = jnp.asarray(np.concatenate([np.ravel(np.asarray(v, dtype=np.float64)) for v in values])
                     if values else np.zeros(0), dtype=jnp.float64)

    def unravel(x):
        if isinstance(x, jax.core.Tracer):
            # split, not slices: the gradient of a split is one concatenate, and
            # the gradient of each slice is a pad to full length, summed
            return [jnp.reshape(part, sh) for part, sh in zip(jnp.split(x, ends[:-1]), shapes)]
        h = np.asarray(x)
        return [jnp.asarray(h[e - n:e].reshape(sh)) for e, n, sh in zip(ends, sizes, shapes)]

    return x0, unravel


def setup(ev, sel: Selection, plan: Plan, label: str) -> Problem:
    """Decision variables, shapes, and the objective/constraints as functions of one flat vector."""
    node, env = sel.node, sel.env
    local, groups, cons, positive = declare(ev, node, env, plan, label)
    check_disc(groups, plan, label)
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
    x0, unravel = flatten([ev.read(s) for s in decision])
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


def bound_rows(pb: Problem, partial: bool = False):
    """(size, rows) where rows are (positions, op, right-ast) for constraints
    that are simple bounds (x >= c, x[i] <= c) on a decision variable; None
    when some constraint is not (unless `partial` skips it). The structural
    pass is shared by the interpreter's box_bounds and the compiler's bound
    emission, so what counts as a simple bound can never drift between them;
    only the right-hand sides' values are produced differently (evaluated
    here, emitted as expressions there)."""
    var_slots = {g.name: g.slots[0] for g in pb.groups if g.kind == "var"}
    offsets, off = {}, 0
    for s in pb.decision:
        size = int(np.prod(s.shape, dtype=int)) if s.shape else 1
        offsets[s.id] = (off, s.shape or ())
        off += size
    rows = []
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
        rows.append((o + np.flatnonzero(np.ravel(mask)), op, right))
    return off, rows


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
    sized = bound_rows(pb, partial)
    if sized is None:
        return None
    off, rows = sized
    lo, hi = np.full(off, -np.inf), np.full(off, np.inf)
    found = False
    for pos, op, right in rows:
        try:
            bound = float(np.asarray(ev.value(ev.eval(right, pb.env))))
        except Exception:
            if partial:
                continue
            return None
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
