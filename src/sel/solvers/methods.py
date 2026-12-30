"""The numeric methods: newton, lbfgs, adam/sgd, the augmented Lagrangian,
derivative-free search, and their shared pieces."""
from __future__ import annotations
from dataclasses import dataclass, field
from functools import partial

import jax
import jax.numpy as jnp
import jax.scipy.optimize
import jax.scipy.sparse.linalg
import numpy as np
from jax.flatten_util import ravel_pytree
from .. import nodes as N
from .._prelude import SADDLE_DENSE_MAX, cone_way_down, curvature_verdict, escape_direction, way_down  # single-sourced: the compiler inlines the same code
from .eigen import blocked_hessian


class _OnFirstUse:
    """scipy.optimize, imported when a method first needs it: the import
    costs 0.2 s, and a first-order run never does."""

    def __getattr__(self, name):
        import scipy.optimize
        return getattr(scipy.optimize, name)


so = _OnFirstUse()
from ..evaluator import Let, group_defs, poison, push_where, src, walk
from ..values import (FLOAT32, PRECISION, UNKNOWN, ChebConst, ChebFn, ChebNFn, Closure, Fn, Range, SelError,
                     Selection, Slot, SlotRef, Thunk, Uninit, Witness)


# module state: assumes selections solve one at a time (Program.run is
# sequential); concurrent solves would need this on the evaluator instead
_DEPTH = [0]
_CONSTRAINED = [False]     # per solve in progress: does it have constraints?


def maybe_jit(f):
    """Compile at the top level; run eagerly inside another solve.

    An inner selection is re-solved for every evaluation of the outer
    objective, each time with a new closure, so compiling it would mean
    recompiling every time. Eager execution reuses JAX's per-operation cache.

    A constrained inner selection is compiled all the same: its multiplier
    loop runs so many different small operations that filling that cache cost
    68 s where compiling costs 2 (cheb(8), one inner solve), and a warm cache
    was still slower, 6 s against 2.
    """
    return jax.jit(f) if _DEPTH[0] <= 1 or _CONSTRAINED[-1] else f


# ---------------------------------------------------------------- constrained optimisation

SADDLE_ONE_PASS = 256      # Hessians up to here are taken in one pass
                           # and up to SADDLE_DENSE_MAX in blocks; beyond, saddles are searched for


def bounds_saddle_check(F, resolve, x, info, lo, hi, retries: int = 3):
    """A solve held only by simple bounds goes straight to L-BFGS-B, whose
    projected gradient test cannot see curvature -- a saddle on the free
    coordinates passes it (review F65, F63). Check the Hessian with the
    active bounds held as equalities; nudge along a negative direction and
    re-solve (`resolve`), and refuse if the saddle survives the retries. A
    check that could not decide is left on the record (review F148).

    An active bound the gradient does not press on is no equality: the
    objective is level across it, so it blocks one side only. x[0] x[1] with
    x[0] >= 0 falls from the origin along (1, -1), which holding x[0] hides."""
    try:
        lo = jnp.asarray(lo, dtype=jnp.float64)
        hi = jnp.asarray(hi, dtype=jnp.float64)
        for k in range(retries + 1):
            xs = jnp.asarray(x, dtype=jnp.float64)
            tol = 1e-6 * (1.0 + jnp.abs(xs))
            low, high = np.asarray(xs <= lo + tol), np.asarray(xs >= hi - tol)
            idle = (low ^ high) & (np.abs(np.asarray(jax.grad(F)(xs)))
                                   <= 1e-6 * (1.0 + abs(float(F(xs)))))
            idx = np.flatnonzero(~(low | high))
            if idx.size == 0 and not idle.any():
                return x, info
            if xs.size > SADDLE_DENSE_MAX:
                free = np.zeros(xs.size)
                free[np.asarray(idx)] = 1.0
                v = escape_direction(F, xs, lambda u: u * free)
                if v is None:
                    info["saddle_unchecked"] = "searched"
                    return x, info
                v = jnp.asarray(v)
            else:
                H = (maybe_jit(jax.hessian(lambda z: F(z)))(xs) if xs.size <= SADDLE_ONE_PASS
                     else jnp.asarray(blocked_hessian(F, xs)))
                Hff = H[idx][:, idx]
                if not bool(jnp.all(jnp.isfinite(Hff))):
                    info["saddle_unchecked"] = True
                    return x, info
                v, least = None, np.inf
                if idx.size:
                    evals, evecs = jnp.linalg.eigh(Hff)
                    bar = -1e-8 * max(1.0, float(jnp.max(jnp.abs(evals))))
                    least = float(evals[0])
                    if least < bar:
                        v = way_down(evals, evecs, bar, k)
                if v is None and idle.any():
                    idx = np.flatnonzero(~(low | high) | idle)
                    at = np.flatnonzero(idle[idx])
                    A = np.zeros((at.size, idx.size))
                    A[np.arange(at.size), at] = np.where(low[idx][at], -1.0, 1.0)
                    v, decided = cone_way_down(np.asarray(H)[np.ix_(idx, idx)], A)
                    if v is None and not decided:
                        info["saddle_unchecked"] = "searched"
                    least = 0.0
                if v is None:
                    info["level"] = least <= 1e-8 * max(1.0, float(jnp.max(jnp.abs(H))))
                    return x, info
                v = jnp.zeros_like(xs).at[idx].set(jnp.asarray(v))
            if k == retries:
                break      # the saddle survived every nudged re-solve
            step = 1e-2 * (1.0 + float(jnp.max(jnp.abs(xs))))
            x2, i2 = resolve(jnp.clip(xs + step * v, lo, hi))
            if float(F(x2)) < float(F(xs)):
                x, info = x2, i2
                if not info.get("converged"):
                    return x, info
            else:
                break      # the nudge found no descent: a true saddle
            # the loop's next pass re-checks the curvature at the new
            # point, so a retry that reached the minimum is never
            # called a saddle (F81)
        info["converged"] = False
        info["stop"] = "a saddle: negative curvature on the free coordinates"
    except Exception:
        info["saddle_unchecked"] = True
    return x, info


def _lagrangian(F, RES, xs, lam, mu, act):
    """(the Lagrangian, the active constraints' Jacobian, its rank)."""
    mu_on = jnp.where(act, mu, 0.0) if act.size else mu

    def lagr(z):
        eqz, inz = RES(z)
        val = F(z) + (lam @ eqz if eqz.size else 0.0)
        if inz.size:
            val = val + mu_on @ inz
        return val

    on = np.flatnonzero(np.asarray(act))    # concrete: act_res is compiled

    def act_res(z):
        eqz, inz = RES(z)
        parts = [eqz] if eqz.size else []
        if on.size:
            parts.append(inz[on])
        return jnp.concatenate(parts) if parts else jnp.zeros(0)

    J = maybe_jit(jax.jacobian(act_res))(xs)
    S = jnp.linalg.svd(J, compute_uv=False)
    return lagr, J, int(jnp.sum(S > (float(S[0]) if S.size else 0.0) * 1e-10))


def _on_tangent(lagr, xs, J, rank):
    """(the Lagrangian's Hessian along the directions the constraints allow,
    those directions as orthonormal rows)."""
    H = (maybe_jit(jax.hessian(lagr))(xs) if xs.size <= SADDLE_ONE_PASS
         else jnp.asarray(blocked_hessian(lagr, xs)))
    _, _, Vt = jnp.linalg.svd(J, full_matrices=True)
    N = Vt[rank:]
    return N @ H @ N.T, N


def reduced_hessian(F, RES, xs, lam, mu, act):
    """The matrix behind the saddle verdict, and the basis it is written in."""
    lagr, J, rank = _lagrangian(F, RES, xs, lam, mu, act)
    return _on_tangent(lagr, xs, J, rank)


def _cone_check(lagr, RES, xs, lam, mu, act, fx):
    """Tight inequalities with no multiplier block one side only. Look for
    negative curvature in that cone: (direction | None, undecided)."""
    act, mu = np.asarray(act, dtype=bool), np.asarray(mu)
    if not act.size:
        return None, False
    weak = act & (mu <= 1e-6 * (1.0 + abs(fx)))
    if not weak.any():
        return None, False
    J = np.asarray(jax.jacobian(lambda z: jnp.concatenate(RES(z)))(xs))
    ne = J.shape[0] - act.size
    strong = np.concatenate([np.ones(ne, bool), act & ~weak])
    Js, Jw = J[strong], J[ne:][weak]
    if Js.shape[0]:
        _, sv, Vt = np.linalg.svd(Js, full_matrices=True)
        N = Vt[int(np.sum(sv > 1e-10 * max(sv[0], 1e-300))):]
    else:
        N = np.eye(xs.size)
    if not N.shape[0]:
        return None, False
    y, decided = cone_way_down(N @ np.asarray(jax.hessian(lagr)(xs)) @ N.T, Jw @ N.T)
    return (None if y is None else N.T @ y), not decided


def tangent_curvature(F, RES, xs, lam, mu, act, retry: int = 0):
    """Is a constrained stationary point a saddle? (verdict, way down).

    F50, widened by the exploration report (17 Dec 2026, elastica): a
    constrained STATIONARY point that is a saddle of the constrained problem
    can be certified from ANY start, not just a seeded one -- the straight rod
    theta = 0 satisfies the Euler elastica's length constraint and its
    first-order conditions at every load, and above lambda_c = pi^2 it is
    unstable, yet the zero start parked there and said converged. So look at
    the Lagrangian's curvature on the constraint tangent space. Inequalities
    do not block the check (review F50): an inactive one constrains nothing
    here, and an active one (`act`) is treated as an equality.

    "clear": it is positive in every free direction; "flat": nowhere negative
    and somewhere zero, exactly; "searched": too large to diagonalize, and a search
    found none; "saddle"; None: the check did not run."""
    try:
        lagr, J, rank = _lagrangian(F, RES, xs, lam, mu, act)
        if xs.size > SADDLE_DENSE_MAX:
            R = np.asarray(jnp.linalg.svd(J, full_matrices=False)[2])[:rank]
            v = escape_direction(lagr, xs, lambda u: u - R.T @ (R @ u))
            return ("searched", None) if v is None else ("saddle", v)
        H, N = _on_tangent(lagr, xs, J, rank)
        level = False
        if N.shape[0]:
            evals, evecs = jnp.linalg.eigh(H)
            bar = -1e-8 * max(1.0, float(jnp.max(jnp.abs(evals))))
            if float(evals[0]) < bar:
                return "saddle", N.T @ way_down(evals, evecs, bar, retry)
            level = float(evals[0]) <= -bar
        fx = float(F(xs))
        v, undecided = _cone_check(lagr, RES, xs, lam, mu, act, fx)
        if np.size(act):
            level |= bool(np.any(np.asarray(act, bool) & (np.asarray(mu) <= 1e-6 * (1.0 + abs(fx)))))
        if v is not None:
            return "saddle", jnp.asarray(v)
        return ("searched" if undecided else "flat" if level else "clear"), None
    except Exception:
        return None, None


def record_curvature(info, verdict, stop):
    """What tangent_curvature found, on the solver's record. Anything short
    of an exact check that ran to its end stays visible (review F50)."""
    if verdict == "saddle":
        info["converged"] = False
        info["stop"] = stop
    info["saddle_unchecked"] = "searched" if verdict == "searched" else True
    if verdict in ("clear", "flat", "saddle"):
        info.pop("saddle_unchecked")
    info["level"] = verdict == "flat"


def multipliers(F, RES, Rval, xs):
    """(Lagrangian gradient, lam, mu, active) at a point: the multipliers
    that make the gradient smallest (least squares; those of inequalities
    nonnegative, and only where the constraint is tight)."""
    g = np.asarray(maybe_jit(jax.grad(F))(xs), dtype=np.float64)
    eq, ineq = Rval(xs)
    if not (eq.size or ineq.size):
        return g, jnp.zeros(0), jnp.zeros(0), ineq
    from scipy.optimize import lsq_linear
    # a float32 solve leaves a tight constraint up to its own violation
    # tolerance away; the slackness test in measure_at keeps the net honest
    act = ineq > -FLOAT32.viol_tol * (1.0 + jnp.abs(ineq)) if ineq.size else ineq
    on = np.flatnonzero(np.asarray(act))

    def tight(z):
        eqz, inz = RES(z)
        return jnp.concatenate([eqz, inz[on]])

    J = np.asarray(maybe_jit(jax.jacobian(tight))(xs), dtype=np.float64)
    m = np.zeros(J.shape[0])
    if J.shape[0]:
        lo = np.concatenate([np.full(eq.size, -np.inf), np.zeros(on.size)])
        m = lsq_linear(J.T, -g, bounds=(lo, np.inf), tol=1e-14).x
        g = g + J.T @ m
    mu = np.zeros(ineq.size)
    mu[on] = m[eq.size:]
    return g, jnp.asarray(m[:eq.size]), jnp.asarray(mu), act


def measure_at(F, RES, Rval, x):
    """Judge a point without moving it: the second opinion behind
    `certify: f64`. Stationarity, feasibility, complementary slackness and
    curvature, all in the precision in force here. Nothing is taken from the
    solver that found the point, its multipliers included, so a small
    gradient here is a proof and a large one cannot be their fault."""
    xs = jnp.asarray(x, dtype=jnp.float64)
    fx = float(F(xs))
    eq, ineq = Rval(xs)
    viol = max(float(max(jnp.max(jnp.abs(eq), initial=0.0),
                         jnp.max(ineq, initial=0.0))), 0.0)
    g, lam, mu, act = multipliers(F, RES, Rval, xs)
    gap = float(np.sum(np.asarray(mu) * np.maximum(0.0, -np.asarray(ineq))))
    gn = float(np.linalg.norm(g))
    grad_ok, slack_ok = grad_converged(gn, fx), grad_converged(gap, fx)
    info = {"iterations": 0, "violation": viol, "grad_norm": gn,
            "converged": bool(grad_ok and slack_ok and viol <= PRECISION.viol_tol)}
    if not grad_ok:
        info["stop"] = f"the float64 gradient at the float32 solution is {gn:.2g}"
    elif viol > PRECISION.viol_tol:
        info["stop"] = (f"constraint violation {viol:.2g} above the "
                        f"tolerance {PRECISION.viol_tol:.0e}")
    elif not slack_ok:
        info["stop"] = (f"complementary slackness: constraints that are "
                        f"not tight still carry {gap:.2g} of the objective")
    if info["converged"] and (eq.size or ineq.size):
        verdict, _ = tangent_curvature(F, RES, xs, lam, mu, act)
        record_curvature(info, verdict, "a saddle: negative curvature along the constraints")
    return np.asarray(xs), info


def constrained(method: str, F, RES, Rval, x0, args, keyed: bool = False, seed: int = 0,
                warmup=None, decay=None, inner=None, bounds=None, _saddle_retry: int = 0):
    """Augmented Lagrangian around a smooth inner solver (`inner` overrides the
    named one: a step rule built by make_rule_solver). `bounds` (lo, hi arrays)
    are the problem's simple-bound constraints: the inner L-BFGS-B enforces
    them by projection, so their residual rows never activate and the final
    gradient check is the projected one."""
    inner = inner or {"newton": newton, "lbfgs": lbfgs, "adam": adam, "sgd": sgd, "diloco": diloco}[method]
    inner_fn = inner
    extra = {"keyed": True, "seed": seed, "warmup": warmup, "decay": decay} if keyed else {}
    if bounds is not None:
        extra["bounds"] = list(zip(bounds[0], bounds[1]))
        x0 = jnp.clip(jnp.asarray(x0, dtype=jnp.float64), bounds[0], bounds[1])
    eq0, in0 = Rval(x0)
    if eq0.size == 0 and in0.size == 0:
        fun = (lambda z, k: F(z, key=k)) if keyed else (lambda z: F(z))
        x, info = inner(fun, x0, *args, **extra)
        info["violation"] = 0.0
        if bounds is not None and not keyed and info.get("converged"):
            x, info = bounds_saddle_check(
                F, lambda z: inner(fun, z, *args, **extra), x, info,
                bounds[0], bounds[1])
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
    # Least-squares multiplier estimate at the start. With lam = 0 the first
    # subproblem is objective + rho/2 ||eq||^2, whose minimum for any
    # norm-constrained problem with objective above rho at the solution is
    # the constraint-violating collapse (for an eigenmode, u = 0) -- and the
    # collapse is a stationary point of the subproblem for EVERY multiplier,
    # so no outer update can leave it. Estimating lam from stationarity at
    # x0 (grad F + J^T lam = 0, solved by least squares) makes a seeded
    # feasible start already stationary for the first subproblem. At the
    # default zero start the Jacobian rows vanish and lam stays 0, so zero
    # starts are untouched; any seeded start gets the estimate, including
    # later stages of a solver chain. A start that is itself a saddle of
    # the constrained problem would be certified by the estimate, so the
    # verdict re-checks the curvature along the constraints (F50).
    estimated = False
    if eq0.size and 0 < eq0.size <= 256 and not keyed \
            and float(jnp.max(jnp.abs(jnp.asarray(x0)))) > 0:
        try:
            J = jax.jacobian(lambda z: RES(z)[0])(jnp.asarray(x0, dtype=jnp.float64))
            g0 = scale * gradF(jnp.asarray(x0, dtype=jnp.float64))
            lam0 = jnp.linalg.lstsq(J.T, -g0)[0]
            if bool(jnp.all(jnp.isfinite(lam0))):
                lam = lam0
                estimated = True
        except Exception:
            pass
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
        for _restore in range(3):
            if viol <= PRECISION.viol_tol:
                break
            # the polish rounds chased stationarity across a long descent and
            # let feasibility drift: restore it with escalating-rho multiplier
            # rounds at the settled scale, then take one last mild polish for
            # the verdict's gradient. The mild polish can itself drift
            # feasibility past the tolerance, so the pair repeats until the
            # verdict's point is feasible (review F64; both paths, not only
            # the rescaled one)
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
            viol = float(max(jnp.max(jnp.abs(eq), initial=0.0), jnp.max(ineq, initial=0.0)))
        # Complementary slackness. Feasible and stationary is not yet optimal:
        # the polish is stationary under the multipliers it WOULD update to,
        # mu + rho g, and one of those can be positive on a constraint that is
        # not tight -- a weight held off its bound by nothing. Each such pair
        # is objective left on the table (for a convex problem the sum of
        # multiplier times slack is exactly the duality gap), so more
        # multiplier rounds close it, and what is left is in the verdict.
        # A solve that already satisfies it passes through untouched.
        def slack_gap(rho_):
            if not ineq.size:
                return 0.0
            m = jnp.maximum(0.0, mu + rho_ * ineq)
            return float(jnp.sum(m * jnp.maximum(0.0, -ineq))) / scale

        def slack_met(g):
            return grad_converged(g, float(F(x)))

        gap = slack_gap(10.0)
        if not slack_met(gap):
            rho3, prev3 = 10.0, gap
            for k in range(20):
                lam = lam + rho3 * eq
                mu = jnp.maximum(0.0, mu + rho3 * ineq)
                if k and gap > 0.25 * prev3:
                    rho3 = min(rho3 * 10.0, 1e4)
                prev3 = gap
                x, polish = inner(L, x, *args,
                                  params=(lam, mu, jnp.asarray(rho3), jnp.asarray(scale)),
                                  compiled=compiled, **extra)
                total += polish["iterations"]
                eq, ineq = Rval(x)
                viol = float(max(jnp.max(jnp.abs(eq), initial=0.0),
                                 jnp.max(ineq, initial=0.0)))
                gap = slack_gap(rho3)
                if viol <= PRECISION.viol_tol and slack_met(gap):
                    break
        slack_ok = slack_met(gap)
        if rescaled:
            # the inner solves ran per-unit, but the verdict and the reported
            # gradient are in the problem's own units: the unscaled Lagrangian
            # gradient is the scaled one divided by the scale (SEL-16: judging
            # the scaled problem lets almost any point pass from a far start)
            gn = polish["grad_norm"] / scale
            polish["grad_norm"] = gn
            fx_true = float(F(x))
            grad_ok = grad_converged(gn, fx_true)
            if not grad_ok and polish.get("resolution") is not None and \
                    grad_converged(gn, fx_true, PRECISION.loose_tol):
                # the inner solver certified stationarity at float64
                # resolution (no descent along the Lagrangian's gradient
                # was resolvable); honor it only when the gradient ALSO
                # passes the loose bar in the problem's own units, so the
                # per-unit rescale cannot smuggle a far point in (SEL-16)
                grad_ok = True
        else:
            # the inner method may hold itself to a stricter bar (newton's
            # deep tolerance); the witness's verdict is the standard one
            # a polish that certified at float64 resolution (lbfgs's
            # descent probe) carries through polish["converged"]
            grad_ok = polish["converged"] or \
                grad_converged(polish["grad_norm"], float(F(x)))
        viol = float(max(jnp.max(jnp.abs(eq), initial=0.0), jnp.max(ineq, initial=0.0)))
        # feasibility is part of the verdict on BOTH paths (review F64):
        # a gradient-stationary point with a violation above tolerance is
        # not a solution, and the stop reason says so
        polish["converged"] = (grad_ok and slack_ok
                               and viol <= PRECISION.viol_tol)
        if polish["converged"]:
            polish.pop("stop", None)
        elif grad_ok and viol > PRECISION.viol_tol:
            polish["stop"] = (f"constraint violation {viol:.2g} above the "
                              f"tolerance {PRECISION.viol_tol:.0e}")
        elif grad_ok:
            polish["stop"] = (f"complementary slackness: constraints that are "
                              f"not tight still carry {gap:.2g} of the objective")
        info = polish
        info["iterations"] = total + polish["iterations"]
        viol = float(max(jnp.max(jnp.abs(eq), initial=0.0), jnp.max(ineq, initial=0.0)))
        info["violation"] = max(viol, 0.0)
    if not keyed and info.get("converged"):
        # a diverging solve can pass the relative gradient test: at
        # |f| ~ 1e308 any gradient is small in proportion (review F67).
        # But a genuinely large answer is not a runaway: at x ~ 2e6
        # with an absolute gradient of zero the solve is simply done
        # (F82). The runaway signature is an objective diving past any
        # scale, or a large iterate whose gradient is not small in
        # ABSOLUTE terms.
        fx = float(F(x))
        xn = float(jnp.max(jnp.abs(jnp.asarray(x))))
        gn = float(info.get("grad_norm", np.inf))
        if (not np.isfinite(fx) or fx <= -1e12
                or ((xn >= 1e6 or abs(fx) >= 1e12)
                    and not gn <= PRECISION.grad_tol)):
            info["converged"] = False
            info["stop"] = "the iterates ran away"
        elif xn >= 1e6:
            # an objective that falls slowly forever (-log(1+x^2), -eps*x)
            # also has a tiny ABSOLUTE gradient far out, so it slips past
            # the test above (review F114). Two probes, each counting
            # only where it keeps the constraints: a 10x stretch of the
            # large coordinates, and a 10x extension of the whole travel
            # from the start -- the second keeps every affine constraint
            # satisfied, so a constraint that ties two growing
            # coordinates together cannot switch the test off (F114,
            # second round). A finished solve does not improve at either
            # (a quadratic bowl explodes); an unbounded one still falls.
            xa = np.asarray(jnp.asarray(x), dtype=np.float64)
            probes = [np.where(np.abs(xa) >= 1e5, xa * 10.0, xa)]
            x0a = np.asarray(jnp.asarray(x0), dtype=np.float64) \
                if x0 is not None else None
            if x0a is not None and x0a.shape == xa.shape:
                probes.append(x0a + 10.0 * (xa - x0a))
                # the travel probe above keeps an affine constraint only
                # when the START satisfied it, and an inequality that
                # became active on the way bends the feasible set away
                # from the travel line -- from such starts the probe
                # point is infeasible and ignored, so a slowly-falling
                # objective tied by a constraint still certified (F114,
                # third round). Remove from the travel the part that
                # changes the constraints active at the answer, and
                # probe along the rest from the final point: for affine
                # constraints the projected step stays exactly feasible,
                # and anything nonlinear is still guarded by the
                # feasibility test below.
                try:
                    xs_p = jnp.asarray(xa.reshape(np.shape(xa)))
                    eqp0, inp0 = Rval(xs_p)
                    actp = np.asarray(
                        inp0 > -1e-6 * (1.0 + jnp.abs(inp0))) \
                        if inp0.size else np.zeros(0, dtype=bool)
                    dtr0 = (xa - x0a).reshape(-1)
                    dtr = dtr0.copy()
                    # a solver may stop NEAR a tying inequality without
                    # touching it (jax 0.12's lbfgs leaves 0.09 of
                    # slack on the two-inequality tie), so a margin
                    # test alone misses the constraint that shaped the
                    # runaway and the scaled travel violates it. Grow
                    # the active set from the constraints the probe
                    # itself would break, and re-project.
                    for _ in range(1 + int(np.size(actp))):
                        def _act_p(z, _a=actp):
                            eqz, inz = RES(z)
                            parts = [eqz] if eqz.size else []
                            if inz.size and bool(np.any(_a)):
                                parts.append(inz[np.where(_a)[0]])
                            return jnp.concatenate(parts) if parts \
                                else jnp.zeros(0)

                        Jp = np.asarray(jax.jacobian(_act_p)(xs_p),
                                        dtype=np.float64)
                        dtr = dtr0.copy()
                        if Jp.size:
                            Jm = Jp.reshape(-1, dtr.size)
                            dtr = dtr0 - np.linalg.pinv(Jm) @ (Jm @ dtr0)
                        cand = xa + 10.0 * dtr.reshape(xa.shape)
                        _, inc = Rval(jnp.asarray(cand))
                        if not inc.size:
                            break
                        bad = np.asarray(inc > PRECISION.viol_tol)
                        if not bool(np.any(bad & ~actp)):
                            break
                        actp = actp | bad
                    if float(np.max(np.abs(dtr))) \
                            > 1e-6 * (1.0 + float(np.max(np.abs(xa)))):
                        probes.append(xa + 10.0 * dtr.reshape(xa.shape))
                except Exception:
                    pass
            for pr in probes:
                zp = jnp.asarray(pr.reshape(np.shape(xa)))
                fp = float(F(zp))
                eqp, inqp = Rval(zp)
                violp = float(max(jnp.max(jnp.abs(eqp), initial=0.0),
                                  jnp.max(inqp, initial=0.0)))
                if (np.isfinite(fp) and violp <= PRECISION.viol_tol
                        and fp < fx - 1e-6 * (1.0 + abs(fx))):
                    info["converged"] = False
                    info["stop"] = "the iterates ran away"
                    break
    if viol > PRECISION.viol_tol and rho >= 1e6:
        # the violation stayed bounded away from zero while the penalty ran up
        info["infeasible"] = True
        info["converged"] = False
    if not keyed and info.get("converged"):
        # until the exact check below has run to its end: be honest about
        # what is left unchecked (review F50), a check that failed included
        info["saddle_unchecked"] = True
        xs = jnp.asarray(x, dtype=jnp.float64)
        _, inv = Rval(xs)
        act = inv > -1e-6 * (1.0 + jnp.abs(inv)) if inv.size else inv
        verdict, v = tangent_curvature(F, RES, xs, lam / scale, mu / scale, act,
                                       _saddle_retry)
        if verdict == "saddle" and _saddle_retry < 3:
            # the retried solve runs the same check (review F65): a repeat
            # that lands on another saddle is nudged again, and the last
            # one is refused below
            step = 1e-2 * (1.0 + float(jnp.max(jnp.abs(xs))))
            try:
                return constrained(method, F, RES, Rval, xs + step * v, args,
                                   keyed=keyed, seed=seed, warmup=warmup,
                                   decay=decay, inner=inner_fn, bounds=bounds,
                                   _saddle_retry=_saddle_retry + 1)
            except Exception:
                return x, info
        record_curvature(info, verdict, "a saddle: negative curvature along the "
                         "constraints survived the retries")
    return x, info


SCALE_NOTE_MAX = 2000      # unknowns: up to here a failed Newton measures how unevenly they are scaled
NEWTON_DENSE_MAX = 400     # above this, Newton is no longer the default choice
NEWTON_STEP_DENSE_MAX = 2048  # above this, its step goes matrix-free (CG on Hessian-vector products)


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

    Above NEWTON_STEP_DENSE_MAX unknowns the step is solved matrix-free by
    conjugate gradients on Hessian-vector products instead of a dense solve."""
    fj, gj, Hj = compiled or _prepare_newton(fun)
    f = lambda z: fj(z, *params)
    g = lambda z: gj(z, *params)
    H = lambda z: Hj(z, *params)
    x = jnp.asarray(x0, dtype=jnp.float64)
    big = x.size > NEWTON_STEP_DENSE_MAX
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
    if not converged and it >= max_iter and x.size <= SCALE_NOTE_MAX:
        # out of steps: say how unevenly the unknowns are scaled, the usual
        # cause. The Hessian's diagonal is each unknown's own curvature; when
        # it spans many decades the line search crawls along the stiff ones.
        try:
            if Hconst is not None:
                d = np.diag(np.asarray(Hconst, dtype=np.float64))
            elif big:                     # matrix-free: one Hessian-vector product an unknown
                eye = np.eye(x.size)
                d = np.array([float(hvp(x, jnp.asarray(eye[i]))[i]) for i in range(x.size)])
            else:
                d = np.diag(np.asarray(H(x), dtype=np.float64))
            d = np.abs(d)
            d = d[np.isfinite(d) & (d > 0)]
            if d.size > 1:
                info["scale_spread"] = float(d.max() / d.min())
        except Exception:
            pass
    return x, info


def _prepare_lbfgs(fun):
    return maybe_jit(jax.value_and_grad(fun))


def resolution_certified(F, x, g, fx: float, gn: float, probe=None) -> bool:
    """The verdict for the gradient-noise regime: is this point stationary
    at the objective's own float64 resolution?

    A warm start that lands within evaluation noise of a minimum can sit
    with a gradient a few percent above grad_tol forever: L-BFGS-B exits
    on its ftol immediately (the objective cannot decrease by more than
    its own noise), so no retry or re-press ever moves it, and the flag
    stays red at the right answer. This certificate replaces that false
    refusal with a measurement, and it is NOT a looser bar: it demands
    (a) the gradient within the loose tolerance -- the bar stochastic
    witnesses are already judged by -- (b) that no descent along -g
    is resolvable ABOVE the objective's own measured evaluation noise,
    and (c) that a short quasi-Newton restart from the point finds no
    decrease above that noise either.

    (b) is proportional, not absolute: a step t along -g must show the
    decrease a real gradient predicts, t * |g|^2 (to within half), and
    only steps whose predicted decrease clears 4x the measured noise
    count as informative -- a noise dip is not a descent. The noise is
    measured by evaluating F at parameter-noise displacements where the
    true change (|g| * 1e-9 scale) is negligible. A merely-stalled point
    fails (b): some informative step visibly descends.

    (c) closes the narrow curved valley (review F110): on the valley
    floor no step straight along -g descends -- the steep walls dominate
    every scale -- yet the floor itself does. Two probes look for it: a
    short L-BFGS-B restart, and (for small problems) a line search along
    the Newton direction of a finite-difference Hessian, which follows
    the floor where the restart stalls. A true float64-resolution
    minimum cannot improve above its own measured noise, so both probes
    come back empty there. A point the probes cannot be run at earns no
    certificate."""
    if not (np.isfinite(gn) and np.isfinite(fx) and gn > 0.0):
        return False
    if not grad_converged(gn, fx, PRECISION.loose_tol):
        return False
    xs = np.asarray(x, dtype=np.float64).ravel()
    gs = np.asarray(g, dtype=np.float64).ravel()
    xn = float(np.linalg.norm(xs))

    def val(z):
        v = float(F(jnp.asarray(z.reshape(np.shape(x)))))
        return v if np.isfinite(v) else fx

    # the objective's own noise, measured where the true change is nil.
    # In a stiff valley the curvature term (1/2) delta^2 |H| dwarfs the
    # true jitter and would inflate the measurement until nothing is
    # resolvable (review F110). So the measurement subtracts the SMOOTH
    # part, predicted from the gradient itself: at +-delta the even part
    # carries the curvature -- measured centrally from the gradients --
    # and the odd part carries the gradient and cubic terms -- predicted
    # by Simpson quadrature of g along the segment. What survives either
    # subtraction is jitter. Several deltas, because noise with a
    # correlation length can hide from any single pair.
    alt = np.array([1.0 if k % 2 == 0 else -1.0 for k in range(xs.size)])
    alt /= np.linalg.norm(alt)
    noise = 64.0 * np.finfo(np.float64).eps * (1.0 + abs(fx))
    for d in (gs / gn, alt):
        for s in (1.0, 2.0, 4.0):
            delta = s * 1e-9 * (1.0 + xn)
            mp = val(xs + delta * d) - fx
            mm = val(xs - delta * d) - fx
            if probe is None:
                noise = max(noise, abs(mp), abs(mm))
                continue
            try:
                gp = np.asarray(probe(xs + delta * d)[1], dtype=np.float64).ravel()
                gm = np.asarray(probe(xs - delta * d)[1], dtype=np.float64).ravel()
            except Exception:
                return False
            even = 0.5 * (mp + mm) - delta * float((gp - gm) @ d) / 4.0
            odd = 0.5 * (mp - mm) - delta * float((gm + 4.0 * gs + gp) @ d) / 6.0
            noise = max(noise, abs(even), abs(odd))

    for c in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
        t = c * (1.0 + xn) / gn
        predicted = t * gn * gn
        if predicted < 4.0 * noise:
            continue                      # a noise dip is not a descent
        if val(xs - t * gs) < fx - max(2.0 * noise, 0.5 * predicted):
            return False                  # real descent: not stationary
    if probe is not None:
        resolvable = max(4.0 * noise, 1e-10 * (1.0 + abs(fx)))
        try:
            res = so.minimize(probe, xs, jac=True, method="L-BFGS-B",
                              options={"maxiter": 25, "maxcor": 10})
            fp = float(res.fun)
            if np.isfinite(fp) and fp < fx - resolvable:
                return False              # the restart descends: a stall, not a minimum
        except Exception:
            return False                  # an unprobeable point earns no certificate
        # the restart can stall exactly like the solve did (same method,
        # same geometry), so also probe the NEWTON direction, which
        # follows a curved valley's floor where -g only sees the walls
        # (review F110). Up to 64 unknowns the Hessian comes from finite
        # differences of the gradient; above that -- where assembling it
        # would cost n gradient evaluations -- the step comes from
        # conjugate gradients on Hessian-vector products, each one a
        # single finite difference of the gradient, so the probe runs at
        # every size and no stall slips through a size limit (the z:[64]
        # padding of the valley did exactly that, F110 third round).
        try:
            h = 1e-6 * (1.0 + xn)
            g0 = np.asarray(probe(xs)[1], dtype=np.float64).ravel()
            if xs.size <= 64:
                H = np.empty((xs.size, xs.size))
                for i in range(xs.size):
                    zi = xs.copy()
                    zi[i] += h
                    H[:, i] = (np.asarray(probe(zi)[1],
                                          dtype=np.float64).ravel() - g0) / h
                H = 0.5 * (H + H.T)
                p = np.linalg.lstsq(H, -g0, rcond=None)[0]
            else:
                def hv(v):
                    vn = float(np.linalg.norm(v))
                    if not vn > 0.0:
                        return np.zeros_like(v)
                    gz = np.asarray(probe(xs + (h / vn) * v)[1],
                                    dtype=np.float64).ravel()
                    return (gz - g0) * (vn / h)
                p = np.zeros_like(g0)
                r = -g0.copy()
                dcg = r.copy()
                rr = float(r @ r)
                for _ in range(min(40, xs.size)):
                    if not np.isfinite(rr) or rr <= 1e-20 * (gn * gn):
                        break
                    Hd = hv(dcg)
                    dHd = float(dcg @ Hd)
                    if not np.isfinite(dHd) or abs(dHd) <= 1e-300:
                        break
                    a = rr / dHd
                    p = p + a * dcg
                    r = r - a * Hd
                    rr2 = float(r @ r)
                    dcg = r + (rr2 / rr) * dcg
                    rr = rr2
            if np.all(np.isfinite(p)) and float(np.linalg.norm(p)) > 0.0:
                for d in (p, -p):         # an indefinite H can flip the step
                    for t in (1.0, 0.5, 0.1, 1e-2, 1e-3):
                        if val(xs + t * d) < fx - resolvable:
                            return False
        except Exception:
            return False                  # an unprobeable point earns no certificate
    return True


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
    if not converged and bounds is None and \
            resolution_certified(lambda z: vg(z, *params)[0], x, g, fx, gn,
                                 probe=fg):
        converged = True
        info["converged"] = True
        info["resolution"] = gn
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

    # each step works in the buffers of the last: x, m and v are gone after it
    @partial(jax.jit, donate_argnums=(0, 1, 2))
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
    x = jnp.array(x0, dtype=jnp.float64, copy=True)     # the step consumes it
    m, v = jnp.zeros_like(x), jnp.zeros_like(x)
    base = jax.random.PRNGKey(seed)
    wu, cosw = float(warmup or 0), 1.0 if decay == "cosine" else 0.0
    for t in range(1, int(steps) + 1):
        x, m, v = step(x, m, v, float(t), float(lr), wu, cosw, float(steps),
                       jax.random.fold_in(base, t), *params)
    del m, v        # room for the gradient below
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


def diloco(fun, x0, inner_rule: str = "adam", lr: float = 1e-2, steps: int = 2000,
           eta: float = 0.7, mu: float = 0.9, H: int = 100, workers: int = 2,
           params=(), compiled=None, keyed: bool = False, seed: int = 0,
           warmup=None, decay=None):
    """DiLoCo (Douillard et al., 2023): K workers run H local inner steps of
    `inner_rule` (persisting their own Adam/SGD moments across rounds) before an
    outer Nesterov momentum step averages displacements `x_shared - x_k`."""
    step_fn = (compiled[inner_rule] if isinstance(compiled, dict) else compiled) or _prepare_first_order(
        fun, keyed, inner_rule
    )
    K = max(1, int(workers or 2))
    H_int = max(1, int(H))
    total = int(steps)
    theta = jnp.array(x0, dtype=jnp.float64, copy=True)
    ms = [jnp.zeros_like(theta) for _ in range(K)]
    vs = [jnp.zeros_like(theta) for _ in range(K)]
    vel = jnp.zeros_like(theta)
    wu, cosw = float(warmup or 0), 1.0 if decay == "cosine" else 0.0
    base = jax.random.PRNGKey(seed)
    eta_f, mu_f = float(eta), float(mu)

    done = 0
    while done < total:
        chunk = min(H_int, total - done)
        delta_sum = jnp.zeros_like(theta)
        for k in range(K):
            xk = jnp.array(theta, dtype=jnp.float64, copy=True)
            mk, vk = ms[k], vs[k]
            w_base = base if k == 0 else jax.random.fold_in(base, k * 1000003)
            for s in range(1, chunk + 1):
                t = done + s
                xk, mk, vk = step_fn(xk, mk, vk, float(t), float(lr), wu, cosw, float(total),
                                     jax.random.fold_in(w_base, t), *params)
            ms[k], vs[k] = mk, vk
            delta_sum = delta_sum + (theta - xk)
        delta_avg = delta_sum / float(K)
        vel = mu_f * vel + delta_avg
        theta = theta - eta_f * (mu_f * vel + delta_avg)
        done += chunk

    del ms, vs, vel
    if keyed:
        return theta, {"iterations": total, "converged": False, "grad_norm": None}
    fx, gr = maybe_jit(jax.value_and_grad(fun))(theta, *params)
    gn = float(jnp.linalg.norm(gr))
    return theta, {"iterations": total, "converged": grad_converged(gn, float(fx), PRECISION.loose_tol),
                   "grad_norm": gn}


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
diloco.prepare = lambda fun, keyed=False: {
    "adam": _prepare_first_order(fun, keyed, "adam"),
    "sgd": _prepare_first_order(fun, keyed, "sgd"),
}
