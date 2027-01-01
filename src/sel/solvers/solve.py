"""Solving a selection end to end: dispatch, witnesses, verdicts, and the
differentiable inner-solve path."""
from __future__ import annotations
from dataclasses import dataclass, field
import jax
import jax.numpy as jnp
import jax.scipy.optimize
import jax.scipy.sparse.linalg
import numpy as np
from jax.flatten_util import ravel_pytree
from .. import _maps, _prelude
from .. import nodes as N
from .._prelude import SADDLE_DENSE_MAX, SEARCHED_NOTE, UNCHECKED_NOTE, flat_tail, gradient_and_hessian, second_order  # single-sourced: the compiler inlines the same code
from ..evaluator import Let, group_defs, poison, push_where, src, walk
from ..values import (PRECISION, UNKNOWN, ChebConst, ChebFn, ChebNFn, Closure, Fn, Range, SelError, SubscriptError,
                     Selection, Slot, SlotRef, Thunk, Uninit, Witness, precision_scope)
from .eigen import eigen_note, eigen_solve
from .plan import EIGEN_METHODS, FREE_METHODS, GRADIENT_METHODS, Plan, SADDLE_METHODS, STOCHASTIC, describe, strategy_plan
from .problem import Group, apply_start, box_bounds, call_bodies, check_disc, declare, is_quadratic, is_saddle, nonsmooth_parts, setup
from .methods import NEWTON_DENSE_MAX, _CONSTRAINED, _DEPTH, maybe_jit, bounds_saddle_check, constrained, derivative_free, grad_converged, lbfgs, measure_at
from .solved import SolvedProblem
from .probe import lower_point
from .rules import make_rule_solver, rule_apply, rule_arity


# ---------------------------------------------------------------- solve


def solve(ev, sel: Selection, via=None, fresh: bool = False, start: dict | None = None,
          held: Witness | None = None) -> Witness:
    """Solve a selection. With `held`, a float32 witness of the same selection,
    do not solve: measure and judge its point in the precision in force."""
    if sel.witness is not None and via is None and not fresh:
        return sel.witness
    if _DEPTH[0] == 0 and not ev.tracing:
        _maps.relieve()                   # a long sweep must not run the process out of memory maps
    _DEPTH[0] += 1
    _CONSTRAINED.append(False)
    try:
        with ev.mode(discovery=False, tracing=False, touched=None, uninit=None, nested_seen=False):
            w = _solve(ev, sel, via, start, held)
        w.dtype = PRECISION.name          # the witness names its working precision
        if held is not None:
            w.dtype = ("solved in f32, certified in f64" if w.certified
                       else "solved in f32, measured in f64")
    finally:
        _DEPTH[0] -= 1
        _CONSTRAINED.pop()
    if (via is None and start is None) or fresh:
        # a top-level run stores its witness even under an override, so every
        # later reference to the selection sees the solution the run returned,
        # not a silent re-solve with the program's own strategy (SEL-4)
        sel.witness = w
    return w


def _solve(ev, sel: Selection, via, start: dict | None = None,
           held: Witness | None = None) -> Witness:
    label = sel.label or sel.node.kind
    plan = strategy_plan(ev, label, via, origin=sel.origin)
    if start:
        # in-place: strategy_plan must keep returning a fresh Plan per call
        plan.start.update(start)
    modes = {}
    if plan.samples is not None:
        modes["samples"] = plan.samples
    if plan.quad is not None:
        modes["quad"] = plan.quad
    if modes:
        with ev.mode(**modes):
            return _solve_plan(ev, sel, plan, label, held)
    return _solve_plan(ev, sel, plan, label, held)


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
    check_disc(o_groups + i_groups, plan, label)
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
    mark = _prelude._LOOSE[0]
    x0, ux = ravel_pytree([jnp.asarray(ev.read(s), dtype=jnp.float64) for s in xs])
    y0, uy = ravel_pytree([jnp.asarray(ev.read(s), dtype=jnp.float64) for s in ys])
    outer_sign = 1.0 if node.kind in ("argmin", "min") else -1.0      # minimiser of outer_sign * f

    def f(x, y, key=None):
        with ev.override({**dict(zip(xs, ux(x))), **dict(zip(ys, uy(y)))}), \
                ev.mode(tracing=True, step_key=key, batch=plan.batch if key is not None else None):
            return outer_sign * ev.scalar(ev.eval(inner.body, env3), label)

    kinks = nonsmooth_parts(inner, ev, env3)

    def verdict(converged, x, y):
        """(converged, reason, note, caveats): a small gradient is not yet an
        equilibrium; neither player may have a better move next to it."""
        ok, note = None, _prelude.UNCHECKED_NOTE.format("")
        if kinks:
            return converged, None, "; " + _prelude.KINK_NOTE.format(", ".join(kinks)), \
                ["non-smooth objective under a gradient method"]
        if not converged:
            return converged, None, "", []
        if jax.config.jax_enable_x64:
            ok, note = _prelude.each_player(f, x, y)
        if ok is None:
            return converged, None, "; " + note, ["saddle check skipped"]
        return ok, None if ok else "a level point that is not an equilibrium", \
            "" if ok else "; " + note, []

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
        eg_conv, stop, more, caveats = verdict(grad_converged(max(gnx, gny), objective), x, y)
        return Witness(label=label, kind=node.kind, values=values, value=value, objective=objective,
                       violation=0.0, method=describe("extragradient", plan), iterations=it,
                       converged=eg_conv, grad_norm=max(gnx, gny),
                       reason=stop or ("gradient" if eg_conv else "iteration limit"),
                       caveats=caveats,
                       note=("saddle point by extragradient (deterministic); the gradient norm "
                             "covers both players; for non-convex games this is a local "
                             "equilibrium at best" + more))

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
    _prelude.all_within(mark, lambda: f(x, y), SubscriptError)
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
    conv, stop, more, caveats = verdict((max(gnx, gny) <= PRECISION.grad_tol * scale) or None, x, y)
    return Witness(label=label, kind=node.kind, values=values, value=value, objective=objective,
                   violation=0.0, method=describe(method, plan), iterations=steps,
                   converged=conv, grad_norm=max(gnx, gny),
                   reason=stop or "budget", caveats=caveats,
                   note=("saddle point by alternating gradient descent-ascent with fresh noise"
                         + (f" and minibatches of {plan.batch}" if plan.batch else "")
                         + " each step; the gradient norm covers both players on the full data; "
                         "for non-convex games this is a local equilibrium at best" + more))





def _equation_evidence(ev, node, env):
    """Equation evidence (follow-up findings report, 17 Dec 2026): a
    least-squares equation can converge to its best COMPROMISE with the
    equation unsatisfied, and the objective number alone cannot say. For
    each objective term that is an integral of squared residuals, measure
    the residual as an RMS over the domain and judge it against the RMS
    size of the residual's own terms (u'', sin(u), ...), so the verdict
    is unit-free. Energies and mixed integrands are left alone: only a
    body that is entirely a sum of squares is an equation residual.
    Returns (entries, note_fragment); entries are (rms, scale, satisfied,
    domain) tuples for the witness's machine-readable field."""
    from ..parser import _additive_terms

    def dig_int(e):
        # unwrap numeric weights: 10 * int[...] (...), int[...] (...) / T
        if isinstance(e, N.Binder) and e.kind == "int":
            return e
        if isinstance(e, N.BinOp) and e.op in ("*", "/"):
            got = dig_int(e.left)
            if got is None and e.op == "*":
                got = dig_int(e.right)
            return got
        return None

    def square_base(e):
        if isinstance(e, N.BinOp) and e.op in ("^", "**") \
                and isinstance(e.right, N.Num) and e.right.text == "2":
            return e.left
        return None

    import dataclasses

    def rebuild(e, f):
        if not dataclasses.is_dataclass(e):
            return e
        kw = {}
        for fld in dataclasses.fields(e):
            v = getattr(e, fld.name)
            if dataclasses.is_dataclass(v):
                kw[fld.name] = f(v)
            elif isinstance(v, tuple):
                kw[fld.name] = tuple(f(x) if dataclasses.is_dataclass(x)
                                     else x for x in v)
            else:
                kw[fld.name] = v
        return type(e)(**kw)

    def subst(e, sub):
        """e with names replaced where they mean what `sub` is about: not
        below a binder, a lambda or a definition that takes the name over."""
        if isinstance(e, N.Name) and e.id in sub:
            return sub[e.id]
        if isinstance(e, N.Lambda):
            return N.Lambda(e.params, subst(e.body, without(sub, e.params)))
        if isinstance(e, N.Def):
            inner = without(sub, e.params or ())
            return dataclasses.replace(e, body=subst(e.body, inner),
                                       where=tuple(subst(d, inner) for d in e.where))
        if isinstance(e, N.Binder):
            taken = binder_names(e)
            if e.kind == "grad" and any(not isinstance(sub.get(nm, N.Name(nm)), N.Name)
                                        for nm in taken):
                # '[y] f(y) at y = 2 t is not '[y] f(2 t): no verdict
                raise SelError("a derivative at a substituted point")
            if e.kind == "grad":        # '[y] f(y) at y = t is '[t] f(t)
                return dataclasses.replace(
                    e, body=subst(e.body, sub),
                    binds=tuple(dataclasses.replace(b, name=sub[b.name].id)
                                if getattr(b, "name", None) in sub else b for b in e.binds))
            inner = without(sub, taken)
            return rebuild(e, lambda c: subst(c, sub if any(c is b for b in e.binds) else inner))
        return rebuild(e, lambda c: subst(c, sub))

    def without(sub, names):
        return {k: v for k, v in sub.items() if k not in names}

    def binder_names(e):
        return {nm for b in e.binds
                for nm in (getattr(b, "names", None) or (getattr(b, "name", None),)) if nm}

    def _walk(e, fn):
        fn(e)
        if dataclasses.is_dataclass(e):
            for fld in dataclasses.fields(e):
                v = getattr(e, fld.name)
                if dataclasses.is_dataclass(v):
                    _walk(v, fn)
                elif isinstance(v, tuple):
                    for x in v:
                        if dataclasses.is_dataclass(x):
                            _walk(x, fn)

    def _names(*es):
        out: set = set()
        for e in es:
            _walk(e, lambda n: out.add(n.id) if isinstance(n, N.Name)
                  else None)
        return out

    def _bound(*es):
        out: set = set()

        def see(n):
            if isinstance(n, N.Binder):
                out.update(binder_names(n))
            elif isinstance(n, (N.Lambda, N.Def)):
                out.update(n.params or ())
        for e in es:
            _walk(e, see)
        return out

    def _captures(d, args):
        # a name used in an argument that is also bound inside the
        # helper (its integration variable, a lambda parameter) would
        # mean the wrong thing after plain substitution -- the verdict
        # would be computed for a different equation (F84). Judge
        # nothing rather than the wrong thing. Passing a parameter its
        # own name, Fpp(y) for Fpp(y) = ..., substitutes identically
        # and is no capture.
        rel = [a for p, a in zip(d.params, args)
               if not (isinstance(a, N.Name) and a.id == p)]
        if not rel:
            return False
        inner = (d.body,) + tuple(getattr(wd, "body", wd)
                                  for wd in (d.where or ()))
        return bool(_names(*rel) & _bound(*inner))

    def free(d):
        """The names a definition takes from around it."""
        inner = (d.body,) + tuple(wd.body for wd in d.where or ())
        return (_names(*inner) - set(d.params or ()) - _bound(*inner, *(d.where or ()))
                - {wd.name for wd in d.where or ()})

    def inline(e, wdefs, depth=0, around=frozenset()):
        # a residual hidden behind a where-definition, r(x) = u'(x)+u(x),
        # must be opened before the terms are counted, or the residual is
        # compared with itself and the ratio is always 1 (review F57)
        if depth > 8:
            return e
        if isinstance(e, N.Call) and isinstance(e.fn, N.Name) \
                and e.fn.id in wdefs:
            d = wdefs[e.fn.id]
            # a function from outside the helper keeps its own meaning of a
            # name: f(t) = y is not the y the helper integrates over. Left
            # closed, the call still evaluates in the scope it came from
            # (F84, fifth round)
            taken = e.fn.id not in helper_fns and free(d) & around
            if d.params and len(d.params) == len(e.args) and not d.where \
                    and not _captures(d, e.args) and not taken:
                sub = {p: a for p, a in zip(d.params, e.args)}
                return inline(subst(d.body, sub), wdefs, depth + 1, around)
        if isinstance(e, N.Binder) and e.kind != "grad":
            around = around | binder_names(e)
        return rebuild(e, lambda c: inline(c, wdefs, depth, around))

    def signed_parts(e, sign, out):
        # additive terms with their signs, distributing numeric factors:
        # (2*(A+B)) -> +2A, +2B; (A - B) -> +A, -B
        if isinstance(e, N.BinOp) and e.op in ("+", "-"):
            signed_parts(e.left, sign, out)
            signed_parts(e.right, sign if e.op == "+" else -sign, out)
        elif isinstance(e, N.Neg):
            signed_parts(e.expr, -sign, out)
        elif isinstance(e, N.BinOp) and e.op == "*" \
                and isinstance(e.left, N.Num):
            sub: list = []
            signed_parts(e.right, sign, sub)
            out.extend((sg, N.BinOp("*", e.left, p)) for sg, p in sub)
        elif isinstance(e, N.BinOp) and e.op in ("*", "/") \
                and isinstance(e.right, N.Num):
            sub2: list = []
            signed_parts(e.left, sign, sub2)
            out.extend((sg, N.BinOp(e.op, p, e.right)) for sg, p in sub2)
        else:
            out.append((sign, e))

    def env_def(name):
        # the program-level definition behind a name, when it is a plain
        # function (params, no recurrence index); the env may hold the
        # forced value, so fall back to the program's def_origin map
        d, e = None, env
        while e is not None:
            t = e.vars.get(name)
            if t is not None:
                d = getattr(t, "node", None)
                break
            e = e.parent
        if d is None:
            d = getattr(getattr(ev, "prog", None), "def_origin", {}).get(name)
        return d if isinstance(d, N.Def) and d.params \
            and not getattr(d, "index", None) else None

    body = node.body
    wdefs: dict = {}
    caller_lets: set = set()
    caller_fns: set = set()
    helper_fns: set = set()         # an opened helper's own where-functions
    pins: dict = {}                 # fresh name -> the program's own function
    for _open in range(8):
        while isinstance(body, Let):
            for d in body.defs:
                if helper_fns:
                    return [], ""   # a scope inside an opened helper
                if getattr(d, "params", None) and not getattr(d, "index", None):
                    wdefs.setdefault(d.name, d)
                    caller_fns.add(d.name)
                elif not getattr(d, "index", None):
                    # a plain constant in the CALLER's where shadows the
                    # program's name for the caller, never for the helper
                    # (F84, third round)
                    caller_lets.add(d.name)
            body = body.body
        # a selection whose whole body is one call to a program-level
        # helper, scan = @[v] res(v, lam0), hides the residual behind that
        # definition exactly as a where-lambda does (F57): open it, so a
        # zero-residual program is judged instead of silently "converged"
        # at residual 15 (blow-up ladder report, 17 Dec 2026)
        if not (isinstance(body, N.Call) and isinstance(body.fn, N.Name)):
            break
        if body.fn.id in wdefs:
            # a where-function is the whole body: its names already mean what
            # they mean here
            d = wdefs[body.fn.id]
            if d.where or len(d.params) != len(body.args) or _captures(d, body.args):
                break
            body = subst(d.body, dict(zip(d.params, body.args)))
            continue
        d = env_def(body.fn.id)
        if d is None or len(d.params) != len(body.args) \
                or _captures(d, body.args):
            break
        sub = {p: a for p, a in zip(d.params, body.args)}
        # a free name of the helper means its PROGRAM-level binding, even
        # when the caller binds the same name as an unknown: res(a) with a
        # free x means x = 4.0, not the selection's x (F84, second round).
        # Pin such names to the program's own plain definition before
        # substituting; when the program has none to pin to, judge nothing
        # rather than the wrong thing.
        inner = (d.body,) + tuple(getattr(wd, "body", wd)
                                  for wd in (d.where or ()))
        hfree = free(d)
        if any(getattr(wd, "index", None) for wd in d.where or ()):
            break                   # a recurrence in the where is not carried
        caller_bound = {getattr(b, "name", None)
                        for b in (getattr(node, "binds", None) or ())}
        # names that mean something else at the call site: the selection's
        # unknowns and the caller's own where-constants (F84, third round)
        shadow = caller_bound | caller_lets
        helper_bound = (set(d.params) | _bound(*inner)
                        | {wd.name for wd in (d.where or ())})

        def _pin(nm, depth=0):
            # the program's own plain definition for nm, with any name in
            # it that the helper would capture (its integration variable)
            # or that the caller shadows pinned in turn: x = y with the
            # helper integrating over y must become the program's y, not
            # the binder's (F84, third round). None = cannot be pinned.
            pd = getattr(getattr(ev, "prog", None),
                         "def_origin", {}).get(nm)
            if depth > 4 or not (isinstance(pd, N.Def) and not pd.params
                                 and not getattr(pd, "index", None)):
                return None
            e2 = pd.body
            need = (_names(e2) - _bound(e2)) & (helper_bound | shadow)
            psub = {}
            for nm2 in sorted(need):
                got = _pin(nm2, depth + 1)
                if got is None:
                    return None
                psub[nm2] = got
            return subst(e2, psub) if psub else e2

        unresolved = False
        # a FUNCTION in the caller's where that shares a name the helper
        # uses free: the helper's f is the PROGRAM's f(t), never the
        # caller's -- constants were already pinned, functions were not,
        # so the verdict was computed for a different equation in both
        # directions (F84, fourth round). Pin by renaming the helper's
        # call to a fresh name that IS the program's function, and open its
        # definition only when no name in it means something else here.
        for nm in sorted(hfree & caller_fns):
            pd = getattr(getattr(ev, "prog", None),
                         "def_origin", {}).get(nm)
            fresh = f"__prog__{nm}"
            try:
                pins[fresh] = ev.lookup(ev.prog.globals, nm)
            except Exception:
                unresolved = True
                break
            if (isinstance(pd, N.Def) and pd.params and not getattr(pd, "index", None)
                    and not free(pd) & (shadow | caller_fns | helper_bound)):
                wdefs[fresh] = N.Def(fresh, pd.params, None, pd.body, pd.where)
            sub[nm] = N.Name(fresh)
        for nm in sorted((hfree & shadow) - caller_fns):
            got = _pin(nm)
            if got is not None:
                sub[nm] = got
            else:
                unresolved = True
        if unresolved:
            break
        # the helper's own plain constants travel with its body: k = 2*c
        # means THIS c, never a program-level k -- wherever in the where
        # chain the constant stands (F84, second round), so collect the
        # constants to a fixpoint before opening the where-functions
        # ... and its own functions under names of their own, or the caller's
        # where-function of the same name answers for them (F84, fifth round)
        own = {wd.name: f"__help{_open}__{wd.name}" for wd in (d.where or ())
               if getattr(wd, "params", None)}
        sub.update({nm: N.Name(fresh) for nm, fresh in own.items()})
        plain = [wd for wd in (d.where or ())
                 if not getattr(wd, "params", None)
                 and not getattr(wd, "index", None)]
        for _pass in range(len(plain) + 1):
            for wd in plain:
                sub[wd.name] = subst(wd.body, sub)
        for wd in (d.where or ()):
            if getattr(wd, "params", None):
                helper_fns.add(own[wd.name])
                wdefs[own[wd.name]] = subst(
                    dataclasses.replace(wd, name=own[wd.name]), sub)
        body = subst(d.body, sub)
    if pins:
        env = env.child(pins)
    terms: list = []
    _additive_terms(body, terms)
    entries, frags = [], []
    plan_terms = []
    for term in terms:
        it = dig_int(term)
        bases = None
        if it is not None and it.binds \
                and all(isinstance(b, N.BindIn) for b in it.binds):
            sgn: list = []
            signed_parts(inline(it.body, wdefs, around=binder_names(it)), +1, sgn)
            maybe = [(sg, square_base(p)) for sg, p in sgn]
            if maybe and all(b is not None for _, b in maybe):
                if any(sg < 0 for sg, _ in maybe):
                    bases = None    # subtracts a square: not a residual
                else:
                    bases = [b for _, b in maybe]
        plan_terms.append((it, bases))
    # a single-term residual, (u'(x))^2 or (r(x))^2 with r opaque, has no
    # independent terms to judge against: the ratio would be 1 by
    # construction, so no verdict and no message (review F57) -- this is
    # also what keeps plain energies silent
    base_parts = []
    for i, (it, bases) in enumerate(plan_terms):
        if bases is None:
            base_parts.append(None)
            continue
        pp = []
        for base in bases:
            got: list = []
            signed_parts(base, +1, got)
            pp.append([p for _, p in got])
        if max(len(p) for p in pp) < 2:
            plan_terms[i] = (it, None)
            base_parts.append(None)
        else:
            base_parts.append(pp)
    # a verdict needs the whole objective to be the equation: when a data
    # term shares the objective, the fit BENDS the solution away from the
    # equation on purpose, and no residual threshold separates "pulled by
    # noise" from "no solution" -- there the number is shown, judged by
    # the reader (the report's own safe version)
    pure = bool(plan_terms) and all(b is not None for _, b in plan_terms)
    for ti, (it, bases) in enumerate(plan_terms):
        if bases is None:
            continue                       # an energy or a mixed integrand
        try:
            measure, spans = 1.0, []
            for b in it.binds:
                dom = b.domain
                if not (isinstance(dom, N.BinOp) and dom.op == ".."):
                    raise ValueError("domain is not a range")
                lo = float(np.asarray(ev.value(ev.eval(dom.left, env))))
                hi = float(np.asarray(ev.value(ev.eval(dom.right, env))))
                measure *= hi - lo
                spans.append(f"{b.name}: {lo:g}..{hi:g}")
            if not measure > 0:
                continue
            # the integrand's helper names (an opened program-level helper's
            # where-defs) live in wdefs, not the env: evaluate the inlined
            # body, as the scale pieces below already do
            it_in = N.Binder("int", it.binds,
                             inline(it.body, wdefs, around=binder_names(it)))
            val = float(np.asarray(ev.value(ev.eval(it_in, env))))
            rms = float(np.sqrt(max(val, 0.0) / measure))
            scale = 0.0
            for plist in base_parts[ti]:
                for p_k in plist:
                    sq = N.Binder("int", it.binds,
                                  N.BinOp("^", p_k, N.Num("2")))
                    pv = float(np.asarray(ev.value(ev.eval(sq, env))))
                    scale = max(scale, float(np.sqrt(max(pv, 0.0) / measure)))
            if not np.isfinite(rms) or not np.isfinite(scale):
                continue
            dom_s = ", ".join(spans)
            if scale <= 0:
                continue
            ok = (rms <= 1e-3 * scale) if pure else None
            entries.append((rms, scale, ok, dom_s))
            frags.append(
                f"equation residual over {dom_s}: RMS {rms:.2g} against "
                f"terms of size {scale:.2g}"
                + ("" if ok is None else
                   " -- satisfied" if ok else
                   " -- NOT satisfied (best fit only)"))
        except Exception:
            continue
    return entries, ("; " + "; ".join(frags) if frags else "")


SCALE_SPREAD_NOTE = 1e6        # Hessian diagonal, largest over smallest: past this, say so (a factor of 1,000 in the units)
SQUARES_SOLVED = 1e-6           # residual, as a fraction of its size at the start: at most this is a solution
SQUARES_BEST_FIT = 1e-3         # and more than this is only a best fit


def _squares_verdict(ev, node, env, pb, method, info, residuals, fx, Fval, x0, xsize=0.0):
    """For an objective that is a sum of squares, whether the minimum found
    is a solution of its equations: (value, value at the start, verdict,
    sentence), verdict True, False or None. None when the objective is not
    one, or the solve gives no minimum to judge."""
    from .squares import sum_of_squares
    if node.kind != "argmin" or pb.cons or method in STOCHASTIC or not info.get("converged"):
        return None
    if any(ok is not None for _, _, ok, _ in residuals):
        return None                      # the integral evidence has already judged it
    if not sum_of_squares(ev, env, node.body, {s.name for s in pb.decision}):
        return None
    f, f0 = max(float(fx), 0.0), float(Fval(jnp.asarray(x0)))
    if not np.isfinite(f) or not np.isfinite(f0):
        return None
    lead = (f"the objective is a sum of squares, zero only where every squared term "
            f"vanishes: it is {f:.2g}")
    if f == 0.0 or f <= 1e-24 * (1.0 + f0):
        return f, f0, True, lead + " -- they all do, to rounding"
    if f0 <= 0.0 or f >= f0:
        return f, f0, None, lead
    part = float(np.sqrt(f / f0))
    ok = True if part <= SQUARES_SOLVED else False if part > SQUARES_BEST_FIT else None
    said = f", a residual {part:.1g} of its size at the start"
    if ok:
        # A start far away makes any minimum a small fraction of it (F283:
        # (x^2 - 2)^2 + (x - 3)^2 from x = 10,000). The fraction then says
        # nothing, and the residual is held against the solution's own size.
        near = float(np.sqrt(f)) / (1.0 + xsize)
        ok = True if near <= SQUARES_SOLVED else False if near > SQUARES_BEST_FIT else None
        if ok is not True:
            said += f" but {near:.1g} of the solution's own"
    return f, f0, ok, (lead + said
                       + ("" if ok is None else " -- they all do" if ok
                          else " -- a best fit, not a solution of them"))


PROBE_MAX = 2000                # unknowns, where there are equality constraints: the
                                # probe then needs their Jacobian, 2n evaluations and
                                # an n-by-n factorisation. Without them it is made at
                                # every size, for a few hundred evaluations.


def _has_equalities(pb, Rval, x) -> bool:
    """Does this problem have equality constraints? (If that cannot be told,
    yes: the probe is then not made above PROBE_MAX.)"""
    if not pb.cons:
        return False
    try:
        return bool(np.size(Rval(jnp.asarray(x, dtype=jnp.float64))[0]))
    except Exception:
        return True


def _solve_plan(ev, sel: Selection, plan: Plan, label: str,
                held: Witness | None = None) -> Witness:
    if held is not None and held.point is None:
        raise SelError(f"'{label}': certify: f64 cannot judge a min-max game; "
                       "drop certify, or solve it with dtype: f64")
    if is_saddle(ev, sel.node, sel.env):
        return solve_saddle(ev, sel, plan, label)
    pb = setup(ev, sel, plan, label)
    mark = _prelude._LOOSE[0]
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
        _CONSTRAINED[-1] = bool(pb.cons)
        Fval, Rval = maybe_jit(F), maybe_jit(RES)
    FGval = maybe_jit(jax.value_and_grad(F))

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
    if (plan.warmup or plan.decay) and method not in ("adam", "sgd", "diloco") \
            and not any(m in ("adam", "sgd", "diloco") for m, _ in (plan.stages or [])):
        raise SelError(f"'{label}': warmup and decay schedule the learning rate of adam or sgd; "
                       "a step rule writes its own schedule")

    if held is not None and method in FREE_METHODS | EIGEN_METHODS:
        raise SelError(
            f"'{label}': certify: f64 judges a point by its gradient, and via {method} "
            + ("does not produce one that passes by design" if method in FREE_METHODS
               else "has its own float64 verdict")
            + "; drop certify, or solve it with dtype: f64")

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
    for seed in ((plan.seeds or [None]) if held is None else [None]):
        fx = None
        if seed is None:
            xs = x0
            if method in GRADIENT_METHODS and held is None:
                # measure (stochastic only): trace F once on a fixed subsample, so this
                # check and the final witness measurement avoid a full-data pass. A
                # stochastic run is judged by value and gradient at the end: one
                # compiled function serves both, so it compiles once
                with ev.mode(measure=plan.measure if method in STOCHASTIC else None):
                    f00 = float(FGval(xs)[0] if method in STOCHASTIC else Fval(xs))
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
        if held is not None:
            x, info = held.point, {}
            if method not in STOCHASTIC:
                x, info = measure_at(F, RES, Rval, held.point)
            info["iterations"] = held.iterations
            if method in STOCHASTIC:
                eq, ineq = Rval(jnp.asarray(x, dtype=jnp.float64))
                info["violation"] = float(max(jnp.max(jnp.abs(eq), initial=0.0),
                                              jnp.max(ineq, initial=0.0), 0.0))
                with ev.mode(measure=plan.measure):
                    gn = float(jnp.linalg.norm(maybe_jit(jax.grad(F))(
                        jnp.asarray(x, dtype=jnp.float64))))
                info["grad_norm"], info["converged"] = gn, None
            elif not held.converged:
                # both precisions have to accept the point
                info["converged"] = False
                info["stop"] = "the float32 solve did not converge"
        elif bounds is not None:
            # every constraint is a simple box bound: let L-BFGS-B project
            blist = list(zip(bounds[0], bounds[1]))
            xb = jnp.clip(jnp.asarray(xs, dtype=jnp.float64), bounds[0], bounds[1])
            x, info = lbfgs(F, xb, *plan.args, bounds=blist)
            if info.get("converged"):
                # the projected gradient test cannot see curvature (F65)
                x, info = bounds_saddle_check(
                    F, lambda z: lbfgs(F, z, *plan.args, bounds=blist),
                    x, info, bounds[0], bounds[1])
            eq, ineq = Rval(x)
            info["violation"] = float(max(jnp.max(jnp.abs(eq), initial=0.0),
                                          jnp.max(ineq, initial=0.0), 0.0))
        elif method in FREE_METHODS:
            Fc = lambda x: float(Fval(jnp.asarray(x)))
            Rc = lambda x: tuple(np.asarray(r) for r in Rval(jnp.asarray(x)))
            x, info = derivative_free(method, Fc, Rc, np.asarray(xs), plan.args,
                                      positive=bool(positive) and x0.size == 1)
        elif method == "eigen":
            if nested:
                raise SelError(f"'{label}': via eigen cannot hold an inner selection")
            REQ = lambda z: jnp.atleast_1d(RES(z)[0])
            n_in = int(np.asarray(Rval(jnp.asarray(xs, dtype=jnp.float64))[1]).size)
            x, info = eigen_solve(F, REQ, n_in, xs, label)
            eq, ineq = Rval(jnp.asarray(x))
            info["violation"] = float(max(jnp.max(jnp.abs(eq), initial=0.0),
                                          jnp.max(ineq, initial=0.0), 0.0))
        elif method == "root":
            from .root import root_solve
            n_in = int(np.asarray(Rval(jnp.asarray(xs, dtype=jnp.float64))[1]).size)
            x, info = root_solve(F, lambda z: jnp.atleast_1d(RES(z)[0]), n_in, xs, label,
                                 *[int(a) for a in plan.args])
        else:
            albounds = (box_bounds(ev, pb, partial=True)
                        if (pb.cons and method == "lbfgs" and not nested) else None)
            x = xs
            # via a >> b: each stage starts from the previous stage's point
            for m, a in (plan.stages or [(method, solver_args)]):
                stage_args = (*a, plan.workers or 2) if m == "diloco" and len(a) == 6 else a
                x, info = constrained(m, F, RES, Rval, x, stage_args,
                                      keyed=m in STOCHASTIC, seed=seed or 0,
                                      warmup=plan.warmup if m in ("adam", "sgd", "diloco") else None,
                                      decay=plan.decay if m in ("adam", "sgd", "diloco") else None,
                                      inner=rule_inner, bounds=albounds)
            if method in STOCHASTIC:
                # judge the result with fixed noise on the full data (or on `measure`
                # sampled rows), not on the last minibatch
                with ev.mode(measure=plan.measure):
                    fx, gx = FGval(jnp.asarray(x))
                fx = float(fx)
                info["grad_norm"] = float(np.linalg.norm(np.asarray(gx)))
                info["converged"] = None        # a step budget, not a convergence test
        if fx is None:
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

    # the solver ran inside a jit, where a subscript cannot raise: ask at the
    # answer, before it is stored
    with ev.mode(measure=plan.measure if method in STOCHASTIC else None):
        at = jnp.asarray(x, dtype=jnp.float64)
        _prelude.all_within(mark, lambda: (F(at), RES(at)), SubscriptError)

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
        except SubscriptError:
            raise       # an inner objective nobody reads the value of can hide one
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
    # double resolution catches that (the catenoid past critical separation).
    # It runs on failed solves too (field report, 17 Dec 2026): past the
    # existence limit the optimizer squeezes razor-thin boundary layers
    # between the nodes and the objective collapses BELOW the true lower
    # bound -- the verdict was already honest there, but the number needs
    # its explanation.
    if (any(isinstance(n_, N.Binder) and n_.kind == "int"
            for tree_, _ in call_bodies(ev, node, pb.env) for n_ in walk(tree_))
            and method not in STOCHASTIC and np.isfinite(fx)):
        try:
            with ev.mode(quad_scale=2):
                fx2 = float(F(jnp.asarray(x)))
        except Exception:
            fx2 = float("nan")
        # nan at the finer rule is the same evidence, stronger: the iterate
        # has structure the current nodes never sample (a comparison with
        # nan is never True, so it must be tested on its own)
        if not np.isfinite(fx2) or abs(fx2 - fx) > PRECISION.grad_tol * (1.0 + abs(fx)):
            info["converged"] = False
            info["requad"] = (sign * fx, sign * fx2)

    # an inner selection's differentiable forward solve can land on a different
    # stationary point than the eager solver; one eager evaluation at the
    # solution is a cheap, decisive check (SEL-2)
    if (pb.nested and not pb.nested_constrained and method in GRADIENT_METHODS
            and method not in STOCHASTIC and np.isfinite(fx)):
        try:
            fe = float(F(jnp.asarray(x), tracing=False))
        except SubscriptError:
            raise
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
    # problems): saddle / flat / strict verdict, exact up to SADDLE_DENSE_MAX
    verdict, curv_note, curv_tried = None, "", False
    grad_x = None
    if (method in GRADIENT_METHODS and method not in STOCHASTIC and not kinks
            and not pb.cons and info.get("converged") and np.isfinite(fx)
            and x0.size > 0):
        if PRECISION.curvature:     # its differencing floors mean nothing in f32
            curv_tried = True
            try:
                if np.size(x) <= SADDLE_DENSE_MAX:
                    # once, for the saddle verdict and the Newton step below
                    grad_x, H_x = gradient_and_hessian(F, x)
                    if info.get("hessian") is None:
                        info["hessian"] = H_x
                verdict, curv_note = second_order(F, x, node.kind, H=info.get("hessian"))
            except Exception:
                verdict = None
        if verdict in (None, "searched"):
            info["saddle_unchecked"] = verdict or True
            verdict = None
    if verdict == "saddle":
        info["converged"] = False       # the gradient test passed, the point is still no optimum

    if method == "root":
        k, me, nu = info["rank"]
        size = f"{me} equations, {nu} unknowns"
        note = (f"a root: {size}" + (f", Jacobian rank {k}, so the root is not isolated" if k is not None and k < nu else "")
                if info["converged"] else
                f"not a root: the closest point, largest residual {info['violation']:.1e}; {size}"
                if info["stationary"] else f"not a root: stopped early; {size}")
        eigen_caveats = []
    elif method == "eigen":
        note, eigen_caveats = eigen_note(info)
    else:
        note = ("best point of a grid search, then refined locally" if method == "grid"
                else curv_note if verdict is not None
                else "local search; convexity is not checked, so this may be a local optimum")
        eigen_caveats = []
    caveats: list = []          # the notes that outrank the boolean, as slugs:
    caveats.extend(eigen_caveats)
    tail = None
    if (info.get("converged") and x0.size == 1 and len(groups) == 1
            and groups[0].kind == "var" and method != "eigen" and np.isfinite(fx)):
        tail = flat_tail(Fval, Rval if pb.cons else None, x, fx, PRECISION.viol_tol)
    # last: look for a lower feasible point next to the answer. Every known way
    # the tests above pass at a non-optimum (tolerances in small units,
    # inflections, bounds without multipliers) leaves one there.
    if (method in GRADIENT_METHODS and method not in STOCHASTIC and not kinks
            and info.get("converged") and np.isfinite(fx) and 0 < np.size(x)
            and (np.size(x) <= PROBE_MAX or not _has_equalities(pb, Rval, x))):
        try:
            fv = lambda z: float(Fval(jnp.asarray(z, dtype=jnp.float64)))
            rv = ((lambda z: Rval(jnp.asarray(z, dtype=jnp.float64))) if pb.cons else None)
            hit = lower_point(fv, rv, np.asarray(x), hessian=info.get("hessian"),
                              eps=float(np.finfo(PRECISION.name).eps))
        except Exception:
            hit = None
        if hit is not None:
            _, f_low, f_here = hit
            note += (f"; a feasible point next to this one has objective {sign * f_low:.9g} "
                     f"against {sign * f_here:.9g} here, so this is not a local optimum -- "
                     "the tests passed on a tolerance (check the objective's units or scale) "
                     "or at a flat point; try another start or rescale")
            caveats.append("a lower point nearby")
            if tail is None and (verdict == "flat" or info.get("level")):
                # no curvature holds the point, and the objective falls: an
                # inflection, or a saddle of higher order. (A flat tail falls
                # for ever, and is called unlocalized below.)
                info["converged"] = False
                info["stop"] = "a level point that is not an optimum"
    # every append below marks a reason the NUMBER may be wrong even when the
    # gradient test passed, and Witness.certified refuses while any is present
    if distinct is not None and distinct > 1:
        note += (f"; the {len(starts)} starts reached {distinct} distinct solutions, "
                 "so the solution is not unique -- the reported one is the best found")
    if info.get("saddle_unchecked"):
        note += "; " + (SEARCHED_NOTE if info["saddle_unchecked"] == "searched"
                        else UNCHECKED_NOTE).format(" along the constraints" if pb.cons else "")
        caveats.append("saddle check skipped")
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
        caveats.append("the zero start never moved")
    if info.get("requad"):
        caveats.append("under-resolved quadrature")
        a, b = info["requad"]
        if np.isfinite(b):
            note += (f"; the integral is under-resolved: the objective is {a:.6g} with the "
                     f"current quadrature but {b:.6g} with twice the points -- raise it with "
                     "quad N in the strategy")
        else:
            note += (f"; the integral is under-resolved: the objective is {a:.6g} with the "
                     "current quadrature but not even finite with twice the points -- the "
                     "iterate has structure between the quadrature nodes; raise quad N in "
                     "the strategy")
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
            caveats.append(f"unresolved basis for '{g.name}'")
    if tail is not None:
        move, far = tail
        at = float(np.asarray(x, dtype=np.float64).ravel()[0])
        u = groups[0].name
        note += (f"; scaling {u} by 10 changes the objective by at most {move:.2g} "
                 f"({sign * fx:.6g} to {sign * far:.6g}) and never worsens it: {u} = {at:.5g} "
                 "is where the gradient fell under the tolerance on a flat tail, not a "
                 "determined value")
        caveats.append("unlocalized")
    # a strict minimum the gradient test passed can still be far from where
    # Newton would go: an objective in small units passes the test at its start.
    # A flat tail has no minimum to step to; "unlocalized" already says so.
    if verdict == "strict" and tail is None and grad_x is not None:
        step = np.linalg.lstsq(np.atleast_2d(info["hessian"]), grad_x.ravel(), rcond=None)[0]
        newton_gap = float(np.linalg.norm(step)) / (1.0 + float(np.linalg.norm(x)))
        if newton_gap > 1e-3:
            info["converged"] = False
            info["stop"] = (f"the Newton step from here is still {newton_gap:.2g} of the "
                            "solution's size")
    if "edge" in info:
        note += (f"; the best value is at the edge of the search grid ({info['edge']:g}), "
                 "so the optimum may lie outside it -- widen the grid with via grid(...)")
        caveats.append("edge of the search grid")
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
    if steppy and method in GRADIENT_METHODS | {"lsq"}:
        caveats.append("piecewise-constant objective under a gradient method")
    elif kinks and method in GRADIENT_METHODS | {"lsq"}:
        caveats.append("non-smooth objective under a gradient method")
    if info.get("inner_mismatch"):
        caveats.append("inner solve mismatch")
    if held is not None:
        starts, distinct = held.starts, held.distinct
        # (the saddle check runs here, in float64: its float32 caveat is settled)
        extra_ = [c for c in held.caveats if c not in caveats
                  and c != "saddle check skipped"]
        caveats.extend(extra_)
        note += ("; solved in float32, then measured in float64 at that point, "
                 "which the float64 pass does not move"
                 + (f" (the float32 solve warned: {', '.join(extra_)})" if extra_ else ""))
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
    if info.get("converged") and info.get("resolution") is not None:
        note += ("; certified at float64 resolution: the gradient "
                 f"({info['resolution']:.2g}) is within the loose tolerance "
                 "and no descent along it is resolvable in the objective's "
                 "own precision")
    if not info.get("converged") and info.get("stop"):
        note += f"; stopped early: {info['stop']}"
    if info.get("infeasible"):
        note += ("; the constraints appear infeasible: the violation stays at "
                 f"{info['violation']:.2g} while the penalty grows")
    if not np.isfinite(objective):
        note += "; the objective is not finite -- it is probably unbounded or overflows float64"
    elif info.get("converged") is False:
        xn = float(np.linalg.norm(np.asarray(x, dtype=np.float64)))
        rising = node.kind in ("argmax", "max")
        # huge in the direction being sought is a runaway; huge the other way
        # (a minimisation stopped at 1e282) is a start far up a steep wall
        toward = objective >= 1e12 if rising else objective <= -1e12
        away = objective <= -1e12 if rising else objective >= 1e12
        if toward or (xn >= 1e6 and not away):
            direction = "above" if rising else "below"
            note += (f"; the objective appears unbounded {direction}: the iterates ran away "
                     f"(|x| ~ {xn:.1g})")
        elif abs(objective) >= 1e12:
            note += (f"; the objective is still {objective:.1g} where the solver stopped: the "
                     "start is far up a steep wall, and each step gains little -- start nearer "
                     "the answer, or rescale the objective (its logarithm, say)")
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
    elif method == "eigen":
        reason = "eigensolve" if info.get("converged") else "stalled"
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
    try:
        residuals, res_note = _equation_evidence(ev, node, env3)
    except Exception:
        residuals, res_note = [], ""
    note += res_note
    if info.get("scale_spread", 0.0) >= SCALE_SPREAD_NOTE:
        note += (f"; newton ran out of steps and the unknowns are unevenly scaled: their curvatures "
                 f"span a factor of {info['scale_spread']:.0e}. Measure each unknown in units that "
                 "make it of size one")
    squares = None
    try:
        squares = _squares_verdict(
            ev, node, env3, pb, method, info, residuals, fx, Fval, x0,
            float(np.max(np.abs(np.asarray(x, dtype=np.float64)), initial=0.0)))
    except Exception:
        pass
    if squares is not None:
        note += "; " + squares[3]
    return Witness(label=label, kind=node.kind, values=values, value=value, objective=objective,
                   violation=info["violation"], method=describe(method, plan),
                   iterations=info["iterations"], converged=info["converged"],
                   grad_norm=info.get("grad_norm"), starts=starts if len(starts) > 1 else [],
                   note=note, inner=inner, distinct=distinct, scope=(ev, env3),
                   reason=reason, curvature=curvature, residuals=residuals,
                   squares=None if squares is None else squares[:3],
                   caveats=caveats, point=np.asarray(x, dtype=np.float64),
                   problem=SolvedProblem(
                       ev, {"samples": ev.samples, "quad": ev.quad,
                            "measure": plan.measure if method in STOCHASTIC else None},
                       pb, env3, x),
                   spectrum=None if method != "eigen" else sign * info["spectrum"])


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
    plan = strategy_plan(ev, label, None, origin=sel.origin)
    modes = {}
    if plan.samples is not None:        # samples/quad on the via line hold here too, not
        modes["samples"] = plan.samples     # only on the non-traced path
    if plan.quad is not None:
        modes["quad"] = plan.quad
    with ev.mode(**modes):
        return _solve_differentiable(ev, sel, plan, label)


def _independent_of_trace(ev, sel: Selection) -> bool:
    """Whether a solved inner selection can be treated as a constant: no slot
    it reaches is overridden by the outer trace, and every free name resolves
    to a plain concrete value (anything opaque -- a helper, a recurrence view,
    an unforced thunk -- disqualifies, conservatively)."""
    import jax.core
    from ..evaluator import walk
    from ..values import DataSet, Thunk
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
    pb = setup(ev, sel, Plan(disc=plan.disc, start=plan.start), label)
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

    def descent_direction(h, gz):
        # |H|^-1 g: Newton where the curvature is positive, downhill where it
        # is negative, and zero along null directions. The signed inverse can
        # go downhill overall while climbing to a maximum along one direction,
        # and the solve then stops on a saddle.
        e, v = jnp.linalg.eigh(0.5 * (h + h.T))
        a = jnp.abs(e)
        keep = a > jnp.finfo(h.dtype).eps * h.shape[0] * jnp.max(a)
        return v @ (jnp.where(keep, 1.0 / jnp.where(keep, a, 1.0), 0.0) * (v.T @ gz))

    def descent_solve(g, x, fun=None):
        # damped Newton on f itself, not just a root of its gradient: plain
        # Newton converges to any stationary point, so an outer selection
        # could differentiate through an inner MAXIMUM (SEL-2). Take every
        # curvature as positive, fall back to the gradient when that leaves
        # no direction, and backtrack on f (Armijo), so the root custom_root
        # differentiates at is a minimum. A
        # while_loop stops at stationarity -- custom_root never differentiates
        # the forward solve, and well-behaved inner problems finish in a few
        # steps, not the full budget.
        fun = f if fun is None else fun
        ts = 2.0 ** -jnp.arange(14.0)

        def step(carry):
            z, _ = carry
            gz = g(z)
            d = descent_direction(jax.jacobian(g)(z), gz)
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

        from .._prelude import _escape_saddle
        return jax.lax.while_loop(keep_going, step, (_escape_saddle(fun, g, x), 0))[0]

    def bfgs_solve(g, x):
        # the forward solve for `via lbfgs`: BFGS in JAX (traceable); the
        # derivative still comes from tangent_solve, so only the root matters
        res = jax.scipy.optimize.minimize(f, x, method="BFGS",
                                          options={"maxiter": 500, "gtol": max(1e-12, PRECISION.gtol ** 1.2)})
        return res.x

    forward = bfgs_solve if plan.method in ("lbfgs", "bfgs") else descent_solve

    def tangent_solve(g, y):
        return min_norm(jax.jacobian(g)(y), y)

    if plan.method == "root":
        # the equations define the answer, so differentiate them, not an optimum's KKT system
        eq0, in0 = pb.RES(pb.x0)
        if in0.size or eq0.size != n:
            raise SelError(f"'{label}': differentiating through via root needs as many equations as "
                           f"unknowns; it has {eq0.size} equations and {n} unknowns")
        ceq = lambda x: pb.RES(x)[0]

        def damped(g, x):
            ts = 2.0 ** -jnp.arange(14.0)

            def step(carry):
                z, k, _ = carry
                r = g(z)
                cand = z - ts[:, None] * min_norm(jax.jacobian(g)(z), r)
                ok = jnp.linalg.norm(jax.vmap(g)(cand), axis=1) <= (1 - 1e-4 * ts) * jnp.linalg.norm(r)
                return jnp.where(jnp.any(ok), cand[jnp.argmax(ok)], z), k + 1, jnp.any(ok)

            return jax.lax.while_loop(
                lambda c: (c[1] < 100) & c[2] & (jnp.max(jnp.abs(g(c[0]))) > 1e-13), step,
                (x, 0, jnp.asarray(True)))[0]

        x = jax.lax.custom_root(ceq, pb.x0, damped, tangent_solve)
    elif pb.cons:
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
    """A solved function variable, callable from Python, in the precision it
    was solved in."""

    def __init__(self, ev, fn: Fn):
        self.ev, self.fn = ev, fn
        self._x64 = bool(jax.config.jax_enable_x64)

    def _at(self, f: Fn, ts):
        with precision_scope(self._x64):
            return np.asarray(f.call(self.ev, tuple(jnp.asarray(t, dtype=jnp.float64)
                                                    for t in ts)))

    def __call__(self, *ts):
        return self._at(self.fn, ts)

    def derivative(self, t, order: int = 1):
        from ..values import DerivFn
        f = self.fn
        for _ in range(order):
            f = DerivFn(f)
        return self._at(f, (t,))

    @property
    def coefficients(self):
        """The raw basis coefficients, in the shape run(start={...}) accepts,
        so one solve can stage the next: run(name, via=..., start={"u": w["u"].coefficients})."""
        return np.asarray(self.ev.read(self.fn.slot))

    def __repr__(self) -> str:
        return repr(self.fn)
