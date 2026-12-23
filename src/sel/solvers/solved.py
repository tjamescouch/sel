"""The problem behind a witness, kept open for questions.

A solve answers one thing, where the optimum is, and its evidence is a few
numbers. `w.problem` lets a reader look around the answer with the same
objective and constraints the solver used: the objective along a line, where
the constraints hold, the curvature the saddle verdict rests on, how far each
squared difference is from zero. Nothing here moves the answer."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .. import nodes as N
from ..evaluator import Let, binder_bound_names, src
from ..values import PRECISION, DataSet, SelError, precision_scope
from .methods import SADDLE_DENSE_MAX, multipliers, reduced_hessian
from .problem import call_bodies

BLOCK = 64          # points evaluated together


def coordinate_names(groups) -> list[str]:
    """One name per entry of the flat unknown: w[3], W[2, 1]; a solved
    function's coefficients are u.c[0], u.c[1], ..."""
    out = []
    for g in groups:
        for s in g.slots:
            base = {"var": g.name, "fun": f"{g.name}.c"}.get(g.kind, s.name)
            shape = tuple(s.shape or ())
            out += [base] if not shape else [
                f"{base}[{', '.join(map(str, ix))}]" for ix in np.ndindex(*shape)]
    return out


class SolvedProblem:
    """`point`: the answer as one flat vector; `names`: what each entry is."""

    def __init__(self, ev, modes: dict, pb, env, point):
        self._ev, self._pb, self._env = ev, pb, env
        self._modes = {"discovery": False, "touched": None, "uninit": None,
                       "nested_seen": False, **modes}
        self._x64 = bool(jax.config.jax_enable_x64)
        self._curvature = self._sizes = None
        self.point = np.asarray(point, dtype=np.float64)
        self.names = coordinate_names(pb.groups)
        self.constrained = bool(pb.cons)

    def _each(self, f, X):
        """f at every row of X, compiled, a block of rows at a time."""
        X = np.asarray(X, dtype=np.float64)
        if X.shape[-1:] != self.point.shape:
            raise SelError(f"a point of this problem has {self.point.size} entries, "
                           f"got an array of shape {X.shape}")
        rows = X.reshape(-1, self.point.size)
        with precision_scope(self._x64), self._ev.mode(**self._modes):
            if self._pb.nested_constrained:     # its inner solve runs eagerly
                vals = [f(jnp.asarray(r), False) for r in rows]
                out = jax.tree.map(lambda *v: np.stack([np.asarray(a) for a in v]), *vals)
            else:
                g = jax.jit(lambda Z: jax.lax.map(lambda z: f(z, True), Z, batch_size=BLOCK))
                out = jax.tree.map(np.asarray, g(jnp.asarray(rows)))
        return jax.tree.map(lambda a: a.reshape(X.shape[:-1] + a.shape[1:]), out)

    def objective(self, X):
        """The objective at a point, or at every row of an array of points."""
        return self._pb.sign * self._each(
            lambda z, t: jnp.asarray(self._pb.F(z, tracing=t)), X)

    def constraints(self, X):
        """(equalities, inequalities) at each point: feasible where the first
        are 0 and the second are <= 0."""
        X = np.asarray(X, dtype=np.float64)
        if self._sizes is None:
            with precision_scope(self._x64), self._ev.mode(**self._modes):
                parts = self._pb.RES(jnp.asarray(self.point), tracing=False)
            self._sizes = tuple(int(p.size) for p in parts)
        n_eq, n_in = self._sizes
        if not n_eq + n_in:             # a map over rows needs something in each
            none = np.zeros(X.shape[:-1] + (0,))
            return none, none
        both = self._each(lambda z, t: jnp.concatenate(self._pb.RES(z, tracing=t)), X)
        return both[..., :n_eq], both[..., n_eq:]

    def violation(self, X):
        """The largest constraint violation at each point."""
        eq, ineq = self.constraints(X)
        return np.maximum(np.abs(eq).max(axis=-1, initial=0.0),
                          ineq.max(axis=-1, initial=0.0))

    def pull_back(self, X, steps: int = 12):
        """Each point moved the least distance (Newton, to first order) onto
        the equality constraints. A straight line leaves a curved constraint
        at once, so a slice of a constrained problem is taken this way."""
        X = np.asarray(X, dtype=np.float64)
        if not self._pb.cons or not self.constraints(self.point)[0].size:
            return X

        def onto(z, t):
            res = lambda y: self._pb.RES(y, tracing=t)[0]
            for _ in range(steps):
                z = z - jnp.linalg.pinv(jax.jacobian(res)(z)) @ res(z)
            return z
        return self._each(onto, X)

    @property
    def tolerance(self) -> float:
        """The violation up to which the solver counts a point as feasible."""
        with precision_scope(self._x64):
            return PRECISION.viol_tol

    def curvature(self):
        """(values, directions): the second derivative at the answer along
        orthogonal unit directions (rows), smallest first, counted so that
        positive means the answer is better than its neighbours, for argmin
        and argmax alike. A negative value is a way to improve: a saddle.
        With constraints these are the directions the constraints allow, and
        the curvature is the Lagrangian's: what the saddle check looks at."""
        if self._curvature is None:
            pb, n = self._pb, self.point.size
            if n > SADDLE_DENSE_MAX:
                raise SelError(f"the curvature of {n} unknowns is too large to "
                               f"diagonalize (the limit is {SADDLE_DENSE_MAX})")
            if pb.nested_constrained:
                raise SelError("the objective contains an inner selection with inequality "
                               "constraints, which has no second derivative to show")
            with precision_scope(self._x64), self._ev.mode(**self._modes):
                xs = jnp.asarray(self.point)
                lam, mu, act = multipliers(pb.F, pb.RES, pb.RES, xs)[1:]
                H, basis = reduced_hessian(pb.F, pb.RES, xs, lam, mu, act)
                vals, vecs = np.linalg.eigh(np.asarray(H, dtype=np.float64))
            self._curvature = vals, vecs.T @ np.asarray(basis, dtype=np.float64)
        return self._curvature

    def residuals(self) -> list:
        """[(expression, values)]: every squared difference in the objective,
        at the answer, once for each place it is used. y - X w from ||y - X w||^2 or sum((y - X w)^2), and one
        value per row or index from a sum or an average of (y - f(x))^2.
        A difference that has a name (r = y - X w, then ||r||^2) is listed as
        the name's definition; one passed to a helper as an argument is not."""
        found = []
        with precision_scope(self._x64), self._ev.mode(tracing=False, **self._modes):
            for tree, env in call_bodies(self._ev, self._pb.node.body, self._env,
                                         every_call=True):
                for e, around, text in _squared_differences(tree, env):
                    if env is None:
                        continue
                    try:
                        v = np.asarray(_over(self._ev, e, around, env), dtype=np.float64)
                    except Exception:
                        continue        # reads a local name that is not visible here
                    # the same text can be two residuals (a helper called on
                    # two data sets): only the same numbers make it a repeat
                    if v.size > 1 and not any(t == text and np.array_equal(v, u, equal_nan=True)
                                              for t, u in found):
                        found.append((text, v))
        return found


def _squared_differences(tree, env=None):
    """(difference, the reductions around it, outermost first, its text).
    Definitions written `where` count among what is around it."""
    out = []

    def is_two(e):
        return isinstance(e, N.Num) and float(e.text) == 2.0

    def subtracts(e):
        """y - f, in whatever order its terms are written: y - a x + b."""
        if isinstance(e, N.Neg):
            return True
        return isinstance(e, N.BinOp) and (e.op == "-" or e.op == "+" and (
            subtracts(e.left) or subtracts(e.right)))

    def subst_names(e, sub):
        if isinstance(e, N.Name) and e.id in sub:
            return sub[e.id]
        if isinstance(e, N.Binder):
            taken = binder_bound_names(e)
            inner = {k: v for k, v in sub.items() if k not in taken}
            if not inner:
                return e
        else:
            inner = sub
        if hasattr(e, "__dataclass_fields__"):
            import dataclasses
            kw = {}
            for fld in dataclasses.fields(e):
                v = getattr(e, fld.name)
                if dataclasses.is_dataclass(v):
                    kw[fld.name] = subst_names(v, inner)
                elif isinstance(v, tuple):
                    kw[fld.name] = tuple(subst_names(x, inner) if dataclasses.is_dataclass(x) else x for x in v)
                else:
                    kw[fld.name] = v
            return type(e)(**kw)
        return e

    def meaning(e, around):
        """The expression a plain name, indexed one (r[i]), or call (r(i)) stands for."""
        for _ in range(20):         # a name for a name; a cycle ends here too
            if isinstance(e, N.Call) and isinstance(e.fn, N.Name):
                d = None
                for a in reversed(around):
                    if isinstance(a, Let):
                        ds = [x for x in a.defs if x.name == e.fn.id]
                        if ds:
                            d = ds[0] if len(ds) == 1 else None
                            break
                    elif e.fn.id in binder_bound_names(a):
                        return e
                else:
                    scope = env
                    while scope is not None and e.fn.id not in scope.vars:
                        scope = scope.parent
                    d = getattr(scope.vars[e.fn.id], "node", None) if scope else None
                if not isinstance(d, N.Def) or not d.params or len(d.params) != len(e.args) or d.where:
                    return e
                e = subst_names(d.body, dict(zip(d.params, e.args)))
                continue
            name = e.base if isinstance(e, N.Index) else e
            if not isinstance(name, N.Name):
                return e
            d = None
            for a in reversed(around):
                if isinstance(a, Let):
                    ds = [x for x in a.defs if x.name == name.id]
                    if ds:
                        d = ds[0] if len(ds) == 1 else None
                        break
                elif name.id in binder_bound_names(a):
                    return e
            else:
                scope = env
                while scope is not None and name.id not in scope.vars:
                    scope = scope.parent
                d = getattr(scope.vars[name.id], "node", None) if scope else None
            if not isinstance(d, N.Def) or d.params is not None:
                return e
            e = d.body
        return e

    def visit(e, around):
        if isinstance(e, Let):
            around = around + (e,)
        if isinstance(e, N.Binder):
            if e.kind not in ("sum", "E"):
                return                  # an integral's residual is equation evidence
            around = around + (e,)
        if isinstance(e, N.BinOp) and e.op in ("^", "**") and is_two(e.right):
            base = e.left
            if isinstance(base, N.Norm) and base.sub in (None, "2"):
                base = base.expr
            whole = meaning(base, around)
            if isinstance(whole, N.BinOp) and subtracts(whole):
                out.append((base, around, src(whole)))
        if hasattr(e, "__dataclass_fields__"):
            for f in e.__dataclass_fields__:
                v = getattr(e, f)
                for x in (v if isinstance(v, tuple) else (v,)):
                    if hasattr(x, "__dataclass_fields__"):
                        visit(x, around)
    visit(tree, ())
    return out


def _over(ev, e, around, env):
    """e for every value of the indices and data rows bound around it."""
    if not around:
        return ev.value(ev.eval(e, env))
    binder, rest = around[0], around[1:]
    if isinstance(binder, Let):
        inner = env.child()
        ev.bind_defs(inner, binder.defs)
        return _over(ev, e, rest, inner)
    if binder.kind == "sum":
        # ranges as the sum itself finds them, from everything in its body:
        # (y[t+1] - y[t])^2 stops one short of the end
        names, fixed = ev.binder_ranges(binder, env)
        sizes = ev.index_grid(names, binder.body, env, fixed)[1]
        grid = jnp.meshgrid(*[jnp.arange(lo, hi) for lo, hi in sizes], indexing="ij")
        v = _each(ev, e, rest, env, names, [g.ravel() for g in grid])
        return v.reshape(grid[0].shape + v.shape[1:])
    return _draws(ev, e, binder.binds, rest, env)


def _draws(ev, e, binds, rest, env):
    if not binds:
        return _over(ev, e, rest, env)
    b = binds[0]
    data = ev.eval(b.dist, env) if isinstance(b, N.BindDraw) else None
    if not isinstance(data, DataSet):
        raise SelError("not a finite data set")
    if len(b.names) != len(data.arrays):
        raise SelError("one name for several columns")
    return jax.lax.map(lambda row: jnp.asarray(
        _draws(ev, e, binds[1:], rest, env.child(dict(zip(b.names, row))))),
        data.arrays, batch_size=BLOCK)


def _each(ev, e, rest, env, names, cols):
    return jax.lax.map(lambda row: jnp.asarray(
        _over(ev, e, rest, env.child(dict(zip(names, row))))), tuple(cols), batch_size=BLOCK)
