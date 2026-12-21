"""Is an objective a sum of squares?

When it is, only the value zero means its equations hold, and a solver that
stops on a stationary point with the value above zero has found the best
compromise, not a solution. The gradient test cannot tell the two apart: the
witness says "converged" for both (convection report, 21 Dec 2026: steady
rolls at a residual of 2e-3 and the fluid at rest at 1e-30 read the same).

The test is on the program's text and errs towards no: anything it does not
recognise is not a sum of squares, and then the witness says nothing.
"""
from .. import nodes as N

DEPTH = 12                      # definitions opened before giving up


def _definition(ev, env, name):
    """The definition behind a name: a where-definition in scope, or the
    program's own."""
    e = env
    while e is not None:
        t = getattr(e, "vars", {}).get(name)
        if t is not None:
            d = getattr(t, "node", None)
            if isinstance(d, N.Def):
                return d
            break
        e = getattr(e, "parent", None)
    d = getattr(getattr(ev, "prog", None), "def_origin", {}).get(name)
    return d if isinstance(d, N.Def) else None


def _even(e):
    if not isinstance(e, N.Num):
        return False
    try:
        v = float(e.text)
    except ValueError:
        return False
    return v > 0 and v == int(v) and int(v) % 2 == 0


def _positive_constant(ev, env, e, unknowns, local, depth):
    """A number above zero that the unknowns cannot change."""
    if depth > DEPTH:
        return False
    if isinstance(e, N.Num):
        try:
            return float(e.text) > 0
        except ValueError:
            return False
    if isinstance(e, N.Name):
        if e.id in unknowns:
            return False
        d = local.get(e.id) or _definition(ev, env, e.id)
        return (d is not None and not d.params and not d.index and not d.where
                and _positive_constant(ev, env, d.body, unknowns, local, depth + 1))
    if isinstance(e, N.BinOp) and e.op in ("*", "/", "+"):
        return (_positive_constant(ev, env, e.left, unknowns, local, depth)
                and _positive_constant(ev, env, e.right, unknowns, local, depth))
    if isinstance(e, N.BinOp) and e.op in ("^", "**"):
        return (_positive_constant(ev, env, e.left, unknowns, local, depth)
                and isinstance(e.right, N.Num))
    return False


def sum_of_squares(ev, env, e, unknowns, local=None, depth=0) -> bool:
    """True when `e` is, as written, a sum of squares with positive weights:
    never below zero, and zero only where every squared piece is zero.
    `unknowns` are the names being solved for."""
    local = local or {}
    if depth > DEPTH:
        return False
    go = lambda x, loc=local, d=depth: sum_of_squares(ev, env, x, unknowns, loc, d)
    const = lambda x: _positive_constant(ev, env, x, unknowns, local, depth)
    if type(e).__name__ == "Let":                       # body where defs
        return go(e.body, {**local, **{d.name: d for d in e.defs if isinstance(d, N.Def)}})
    if isinstance(e, N.BinOp):
        if e.op == "+":
            return go(e.left) and go(e.right)
        if e.op in ("^", "**"):
            return _even(e.right)
        if e.op == "*":
            return ((go(e.left) and (go(e.right) or const(e.right)))
                    or (const(e.left) and go(e.right)))
        if e.op == "/":
            return go(e.left) and const(e.right)
        return False
    if isinstance(e, N.Binder):
        return e.kind in ("int", "sum") and go(e.body)
    if isinstance(e, N.App):                            # 3 (x - 1)^2: a number beside a square
        return const(e.fn) and go(e.arg)
    if isinstance(e, N.Call) and isinstance(e.fn, N.Name) and e.fn.id not in unknowns:
        d = local.get(e.fn.id) or _definition(ev, env, e.fn.id)
        if d is None or not d.params or d.index or len(d.params) != len(e.args):
            return False
        # the helper's own text decides: a sum of squares whatever it is given
        inner = {**local, **{w.name: w for w in d.where if isinstance(w, N.Def)}}
        for p in d.params:
            inner.pop(p, None)
        return sum_of_squares(ev, env, d.body, set(unknowns) | set(d.params), inner, depth + 1)
    if isinstance(e, N.Name) and e.id not in unknowns:
        d = local.get(e.id) or _definition(ev, env, e.id)
        if d is None or d.params or d.index:
            return False
        inner = {**local, **{w.name: w for w in d.where if isinstance(w, N.Def)}}
        return sum_of_squares(ev, env, d.body, unknowns, inner, depth + 1)
    return False
