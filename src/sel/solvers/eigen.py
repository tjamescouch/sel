"""The eigen path: ground states as generalized eigenproblems.

A selection of the shape

    @[v] quadratic(v)  st  quadratic_norm(v) = 1  [, linear(v) = 0 ...]

is, after discretization, exactly the generalized symmetric eigenproblem
A x = lambda B x restricted to the null space of the linear constraints:
the Rayleigh quotient's minimum over the discrete space. An iterative
solver walks toward that minimum; an eigensolve just takes it, globally,
with no starting point, no line search, and no gradient bar to stall
under -- the class every quantum ground state on the examples page
belongs to (and every excited state too: its orthogonality constraints
are homogeneous linear in the unknown).

via eigen is explicit and honest about its shape requirements: the
objective must be purely quadratic in the unknown's coefficients (no
constant, no linear, no higher terms -- each is probed, not assumed),
the constraints must be exactly one positive unit-norm quadratic plus
any number of homogeneous linear equalities, and anything else is
refused with the reason, never silently approximated.

The solve itself: project out the linear constraints (null-space basis
Z), whiten the norm form B (a direction the norm misses to rounding is a
genuinely free coordinate and the objective is MINIMISED over it; a
nearly-null direction of an ill-conditioned basis whose elimination
would collapse is dropped instead, per direction, and reported -- a
nearly degenerate basis is a fact about the discretization the witness
must surface, not hide), and take the lowest eigenpair of the whitened
operator. The returned x satisfies the norm
constraint to machine precision by construction.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from ..values import SelError

# dense assembly: n^2 Hessian entries and an O(n^3) eigensolve. A laptop
# takes cheb(16, 16, 16), 4096 coefficients, in half a minute and
# cheb(20, 20, 20), 8000, in about two. An iterative eigensolver (lobpcg) was
# tried instead (19 Dec 2026, a box eigenproblem at n = 216, 512 and 1000):
# after 1000 iterations its backward error was still 6e-8, and the witness
# asks 1e-10. A Chebyshev basis makes the norm form nearly singular, with
# condition number 3e7, 8e8 and 1e10 at those sizes
EIGEN_DENSE_MAX = 8192
# above this the Hessians are built a block of columns at a time, so memory
# is the matrices themselves and not every tangent of the integrand at once
EIGEN_ONE_PASS = 2048
EIGEN_BLOCK = 256


def _columns(g, n, at=None):
    """Yield (slice, derivative of g along those unit vectors), n in all,
    at the point `at` (zero by default)."""
    z = jnp.zeros((n,), dtype=jnp.float64) if at is None else at
    block = jax.jit(lambda V: jax.vmap(lambda v: jax.jvp(g, (z,), (v,))[1])(V))
    for i in range(0, n, EIGEN_BLOCK):
        rows = slice(i, min(i + EIGEN_BLOCK, n))
        V = np.zeros((EIGEN_BLOCK, n))          # one shape, so one compile
        V[np.arange(rows.stop - i), np.arange(i, rows.stop)] = 1.0
        yield rows, np.asarray(block(jnp.asarray(V)), dtype=np.float64)[:rows.stop - i]


def blocked_hessian(F, z):
    """The Hessian at z, a block of columns at a time."""
    A = np.empty((z.size, z.size))
    for at, cols in _columns(jax.grad(F), z.size, z):
        A[at] = cols
    return A


# A problem is compact when its Hessian, every column at once, is a few
# megabytes. Only those are compiled whole. Compiling a large one whole was
# tried (21 Dec 2026) and is far worse than calling it eagerly: an orbital
# with a million quadrature points went from 3.7 GB and 28 s to 75 GB and
# 109 s, and a 4096-unknown box from 1.9 GB to 29 GB.
EIGEN_COMPACT = 4_000_000       # unknowns x the largest array inside the objective or constraints


def _compact(fns, z):
    """Whether every function's largest array (inputs it closes over
    included), times the number of unknowns, stays under EIGEN_COMPACT.
    Found by tracing, which runs nothing. False when that cannot be told."""
    def sizes(jaxpr):
        for v in jaxpr.constvars:
            yield int(np.prod(v.aval.shape))
        for eqn in jaxpr.eqns:
            for v in eqn.outvars:
                yield int(np.prod(v.aval.shape))
            for sub in jaxprs_in_params(eqn.params):
                yield from sizes(sub)
    try:
        from jax.extend.core import jaxprs_in_params
        peak = max(max(sizes(jax.make_jaxpr(f)(z).jaxpr), default=1) for f in fns)
    except Exception:
        return False
    return z.size * peak <= EIGEN_COMPACT


def _objective_hessian(F, z):
    if z.size <= EIGEN_ONE_PASS:
        return np.asarray(jax.hessian(F)(z), dtype=np.float64)
    return blocked_hessian(F, z)


def _constraint_hessians(REQ, z, m):
    """One matrix per constraint, or None for one that is exactly linear."""
    n = z.size
    if n <= EIGEN_ONE_PASS:
        return list(np.asarray(jax.hessian(REQ)(z), dtype=np.float64).reshape(m, n, n))
    H = [None] * m
    for at, cols in _columns(jax.jacrev(REQ), n):
        cols = cols.reshape(-1, m, n)
        for i in range(m):
            if H[i] is None and np.any(cols[:, i]):
                H[i] = np.zeros((n, n))
            if H[i] is not None:
                H[i][at] = cols[:, i]
    return H


def _shape_error(label, what):
    return SelError(
        f"'{label}': via eigen solves @[v] quadratic(v) st quadratic_norm(v) = 1 "
        f"(plus homogeneous linear equalities such as orthogonality to an "
        f"earlier state), but {what}; use lbfgs or newton for this program")


def eigen_solve(F, REQ, n_ineq, x0, label):
    """Assemble A, B and the linear rows from F and the equality residuals,
    verify the quadratic shape by probing, and return (x, info)."""
    n = int(np.asarray(x0).size)
    if n == 0:
        raise _shape_error(label, "there is nothing to choose (0 unknowns)")
    if n > EIGEN_DENSE_MAX:
        raise SelError(
            f"'{label}': via eigen assembles dense matrices and {n} unknowns "
            f"is past its {EIGEN_DENSE_MAX} limit; use a smaller disc, "
            "or lbfgs >> newton")
    if n_ineq:
        raise _shape_error(label, "it has inequality constraints")
    z = jnp.zeros((n,), dtype=jnp.float64)
    # A compact problem is compiled whole: the objective with its gradient and
    # Hessian as one function, the constraints with theirs as another. Called
    # eagerly, every operation inside them is a compilation of its own: a
    # 32-unknown program made 506 of them, 20 of its 30 seconds.
    compact = _compact((F, REQ), z)
    if compact:
        F, REQ = jax.jit(F), jax.jit(REQ)

    # ---- the objective: f(x) = 1/2 x^T A x, verified not assumed
    if compact:
        f0, g0, A = jax.jit(lambda v: (F(v), jax.grad(F)(v), jax.hessian(F)(v)))(z)
        f0, g0, A = float(f0), np.asarray(g0, dtype=np.float64), np.asarray(A, dtype=np.float64)
    else:
        f0 = float(F(z))
        g0 = np.asarray(jax.grad(F)(z), dtype=np.float64)
        A = _objective_hessian(F, z)
    A = 0.5 * (A + A.T)
    sA = float(np.max(np.abs(A))) if A.size else 0.0
    if sA == 0.0 or not np.isfinite(sA):
        raise _shape_error(label, "its objective has no quadratic part at all")
    if abs(f0) > 1e-9 * sA:
        raise _shape_error(label, f"its objective has a constant part (f(0) = {f0:g})")
    if float(np.max(np.abs(g0))) > 1e-9 * sA:
        raise _shape_error(label, "its objective has a linear part (grad f(0) is not 0)")
    key = jax.random.PRNGKey(0)
    for k in range(2):
        xp = jax.random.normal(jax.random.fold_in(key, k), (n,), dtype=jnp.float64)
        fq = 0.5 * float(xp @ (A @ xp))
        if abs(float(F(xp)) - fq) > 1e-8 * (1.0 + abs(fq)):
            raise _shape_error(label, "its objective is not quadratic "
                                      "(cubic or higher terms survive the probe)")

    # ---- the constraints: one unit norm, the rest homogeneous linear
    r0 = np.atleast_1d(np.asarray(REQ(z), dtype=np.float64))
    m = r0.size
    if m == 0:
        raise _shape_error(label, "it has no constraints, so the minimum is v = 0; "
                                  "eigen needs the unit norm st <quadratic> = 1")
    if compact:
        J0, Hc = jax.jit(lambda v: (jax.jacobian(REQ)(v), jax.hessian(REQ)(v)))(z)
        Hc = list(np.asarray(Hc, dtype=np.float64).reshape(m, n, n))
    else:
        J0, Hc = jax.jacobian(REQ)(z), _constraint_hessians(REQ, z, m)
    J0 = np.atleast_2d(np.asarray(J0, dtype=np.float64)).reshape(m, n)
    for k in range(2):
        xp = jax.random.normal(jax.random.fold_in(key, 7 + k), (n,), dtype=jnp.float64)
        xq = np.asarray(xp)
        rq = 0.5 * np.array([0.0 if H is None else xq @ (H @ xq) for H in Hc]) \
            + J0 @ xq + r0
        rp = np.atleast_1d(np.asarray(REQ(xp), dtype=np.float64))
        if float(np.max(np.abs(rp - rq))) > 1e-8 * (1.0 + float(np.max(np.abs(rq)))):
            raise _shape_error(label, "a constraint is not quadratic in the unknown")

    B, rows = None, []
    for i in range(m):
        Hi = None if Hc[i] is None else 0.5 * (Hc[i] + Hc[i].T)
        hn = 0.0 if Hi is None else float(np.max(np.abs(Hi)))
        jn = float(np.max(np.abs(J0[i])))
        scale = max(hn, jn, 1e-300)
        if hn <= 1e-9 * scale and abs(r0[i]) <= 1e-9 * max(jn, 1e-300):
            rows.append(J0[i])                      # homogeneous linear
        elif jn <= 1e-9 * scale and r0[i] < 0.0:
            Bi = Hi / (2.0 * (-r0[i]))              # x^T Bi x = 1
            if B is not None:
                raise _shape_error(label, "it has two quadratic norm constraints; "
                                          "eigen takes exactly one")
            B, norm_i = Bi, i
        else:
            raise _shape_error(
                label, f"constraint {i + 1} is neither a homogeneous linear equality "
                       f"nor a positive unit norm (value at 0: {r0[i]:g})")
    if B is None:
        raise _shape_error(label, "none of its constraints is a unit norm "
                                  "st <quadratic> = 1")

    # ---- project, whiten, solve
    del Hc, Hi
    import scipy.linalg as sla     # on first use: importing scipy costs 0.2 s
    Z = sla.null_space(np.vstack(rows)) if rows else None
    if Z is not None and Z.shape[1] == 0:
        raise _shape_error(label, "the linear constraints leave no freedom")
    Ap = A if Z is None else Z.T @ A @ Z
    Bp = B if Z is None else Z.T @ B @ Z
    Ap, Bp = 0.5 * (Ap + Ap.T), 0.5 * (Bp + Bp.T)
    S, U = np.linalg.eigh(Bp)
    smax = float(S[-1]) if S.size else 0.0
    if smax <= 0.0:
        raise _shape_error(label, "the norm form is not positive on the feasible space")
    n_neg = int(np.sum(S < -1e-8 * smax))
    if n_neg:                        # indefinite: it is not a norm at all (F98)
        raise _shape_error(label, f"the norm form is negative along {n_neg} "
                                  "direction(s), so it is not a norm")
    keep = S > max(S.size * np.finfo(np.float64).eps, 1e-14) * smax
    dropped = int(np.sum(~keep))
    if not bool(np.any(keep)):
        raise _shape_error(label, "the norm form is numerically zero")
    S1, P1 = S[keep], U[:, keep]
    A11 = P1.T @ Ap @ P1
    A11 = 0.5 * (A11 + A11.T)
    rt = np.sqrt(S1)
    schur, P0 = None, None
    if dropped:
        # the norm cannot see these directions, so as far as the
        # constraint knows they are free, and the honest treatment is
        # to MINIMIZE the objective over them (Schur complement) --
        # zeroing them silently restricted the problem (F98). That
        # needs the objective bounded along them, refused otherwise.
        # Whether the elimination is kept is decided below, against
        # the original pencil: directions that are only NEARLY null
        # (an ill-conditioned norm, not an absent one) can make the
        # elimination explode, and then the classical fallback is to
        # drop them -- the caveat says which happened.
        P0 = U[:, ~keep]
        A00 = P0.T @ Ap @ P0
        A01 = P1.T @ Ap @ P0
        anorm = float(np.linalg.norm(Ap)) + 1e-300
        s0, u0 = np.linalg.eigh(0.5 * (A00 + A00.T))
        s0max = max(float(s0[-1]), 0.0)
        # Each null direction is judged on ITS OWN norm content (F103):
        # one that the norm misses only to rounding is a genuinely free
        # direction (an absent variable), while one that carries real
        # (if tiny) content is a nearly-null direction of an
        # ill-conditioned basis. The unboundedness refusals apply only
        # to the first kind: along a nearly-null direction the
        # objective's curvature is rounding noise, and refusing on
        # noise turned away bounded problems a harmonic oscillator
        # among them (F102) -- those directions are DROPPED instead,
        # which the caveat reports.
        content = np.abs(S[~keep]) @ (u0 ** 2)      # per A00-eigendirection
        # Which null directions is the norm EXACTLY blind to? The old
        # test compared `content` with the same threshold that selected
        # the null directions, so it was vacuously true and every
        # nearly-null direction of an ill-conditioned basis counted as
        # absent -- and got REFUSED as unbounded where the honest
        # treatment is to drop it (review F102, second round). The real
        # discriminator is exactness: a variable the norm never mentions
        # gives an exactly zero B-action (autodiff of a quadratic that
        # omits it produces exact zeros, and exact cancellation like
        # (p0 - p1)^2's null direction survives in floats), while basis
        # near-degeneracy never lands on exact zero.
        absent = np.max(np.abs(Bp @ (P0 @ u0)), axis=0) == 0.0
        # Two tiers of refusal (reviews F102 and F130). The measured
        # scales separate cleanly: along a nearly-null direction of an
        # ill-conditioned basis the curvature is rounding (|s0| ~ 1e-13
        # anorm at worst) and the coupling at most ~1e-7 anorm, while a
        # truly unbounded objective puts order-anorm curvature or
        # coupling there. HARD signals -- far above anything rounding
        # can produce -- refuse regardless of exactness; soft ones
        # refuse only along directions the norm is EXACTLY blind to,
        # and are otherwise dropped as basis noise.
        neg_hard = s0 < -1e-8 * anorm
        neg = s0 < -1e-10 * max(s0max, anorm * 1e-3)
        if bool(np.any(neg_hard)) or bool(np.any(neg & absent)):
            raise _shape_error(
                label, f"the objective is unbounded below along "
                       f"{int(np.sum(neg_hard | (neg & absent)))} direction(s) the "
                       "norm does not constrain")
        C = A01 @ u0                       # coupling, in A00's eigenbasis
        # "positive curvature" must clear the matrix's own rounding
        # floor: when every null-direction curvature is rounding, s0max
        # is rounding too, and a +1e-16 then counted as positive -- the
        # coupling test below was skipped and the elimination divided
        # by that noise, so some unbounded problems with a linear
        # coupling converged (review F131). The floor is eps*anorm, the
        # size of cancellation noise in the projected block: s0max at
        # or under it means every curvature is noise and ALL stay flat,
        # where the coupling refusals see them. Above the floor the
        # original relative rule stands -- aufbau's z3d carries real
        # curvatures of 1e-13 against an anorm of 884 (4700x the
        # floor), and a bar at any fixed fraction of anorm would throw
        # them away and move the answer by 4e-6 (CI caught exactly
        # that).
        if s0max <= 10.0 * np.finfo(float).eps * anorm:
            pos0 = np.zeros_like(s0, dtype=bool)
        else:
            pos0 = s0 > 1e-12 * (s0max + 1e-300)
        # "Flat", for the refusal below, needs a wider bar than pos0's. One
        # small real curvature sets s0max, the rounding of the others then
        # clears 1e-12 of it, and whether an unbounded problem was refused
        # came down to the sign of that rounding (review F131, second round).
        # A curvature under 1e-14 of the form's own size cannot be told from
        # zero, and with a HARD coupling the minimum it would imply is at
        # |v| > 1e10: refuse. z3d's small real curvatures are as small, but
        # nothing couples to them hard, so they are still eliminated.
        flat = (s0 <= 1e-12 * (max(s0max, 1e-2 * anorm) + 1e-300)) & ~neg
        cpl2 = np.einsum("ij,ij->j", C, C)
        coupled_hard = cpl2 > (1e-4 * anorm) ** 2
        coupled = cpl2 > (1e-8 * anorm) ** 2
        if bool(np.any(flat & coupled_hard)) \
                or bool(np.any(flat & absent & coupled)):
            raise _shape_error(
                label, "the objective is unbounded below along a direction "
                       "the norm does not constrain (zero curvature with "
                       "a linear coupling)")
        # eliminate (minimise over) the positive-curvature directions;
        # nearly-null directions with negative or flat noise curvature
        # simply keep coefficient zero -- dropped, not refused

    def _solve_reduced(mask):
        # mask: which null eigendirections to eliminate (Schur) over
        do = dropped and bool(np.any(mask))
        if do:
            Ce = C[:, mask]
            A11s = A11 - (Ce / s0[mask]) @ Ce.T
        else:
            A11s = A11
        A11s = 0.5 * (A11s + A11s.T)
        M = A11s / np.outer(rt, rt)        # whiten the kept norm block
        M = 0.5 * (M + M.T)
        lam, V = np.linalg.eigh(M)   # F is sign-folded: the minimum is wanted
        ya = V[:, 0] / rt                  # coefficients in the P1 basis
        y = P1 @ ya
        cbn = np.zeros(int(np.sum(mask)) if do else 0)
        if do:
            beta = -(C[:, mask].T @ ya) / s0[mask]
            y = y + P0 @ (u0[:, mask] @ beta)
            # the norm content each eliminated component carries,
            # against the kept block's exact 1: a correct elimination's
            # stays at rounding even when the free coordinate is large
            # (1e-15 * 50000^2 ~ 1e-6), while a collapse through a
            # nearly-null direction's is order one or more -- its beta
            # is coupling over noise curvature (F102, F103)
            cbn = content[mask] * (beta ** 2)
        return A11s, lam, ya, y, cbn

    mask = pos0.copy() if dropped else None
    A11s, lam, ya, y, cbn = _solve_reduced(mask)
    lam0 = float(lam[0])
    if dropped:
        # a direction whose eliminated component carries real norm
        # content is a variational collapse through the basis
        # degeneracy (the Rayleigh quotient dives through tiny
        # x^T B x), not a minimisation: drop the offenders, one round
        # at a time, and keep the genuinely free directions -- the
        # one-for-all fallback zeroed absent variables too (F103)
        for _ in range(int(np.sum(pos0)) + 1):
            if cbn.size == 0:
                break
            bad = ~np.isfinite(cbn) | (cbn > 1e-3)
            if not bool(np.any(bad)):
                break
            mask[np.flatnonzero(mask)[bad]] = False
            A11s, lam, ya, y, cbn = _solve_reduced(mask)
            lam0 = float(lam[0])
    eliminated = bool(dropped) and bool(np.any(mask))
    x = y if Z is None else Z @ y
    j = int(np.argmax(np.abs(x)))
    if x[j] < 0:                     # deterministic sign for the eigenvector
        x = -x
    # an eigenvector's scale is free and the constraint is exactly
    # quadratic, so a closing rescale satisfies the unit norm to machine
    # precision -- in the residual's own arithmetic, which can differ
    # from the assembled B by O(eps * cond)
    for _ in range(2):
        rx = float(np.atleast_1d(np.asarray(REQ(jnp.asarray(x))))[norm_i])
        q = rx / (-r0[norm_i]) + 1.0
        if np.isfinite(q) and q > 0.0:
            x = x / np.sqrt(q)

    resid = float(np.linalg.norm(A11s @ ya - lam0 * (S1 * ya)))
    # the backward error of the generalized eigenpair: resid relative to
    # (|A| + |lambda| |B|) |y|, the standard yardstick -- a residual
    # measured against |Ap y| alone collapses when the whitened vector
    # is large with cancellation (condition ~1e12), failing exact pairs
    rscale = ((float(np.linalg.norm(A11s)) + abs(lam0) * float(np.linalg.norm(S1)))
              * float(np.linalg.norm(ya)) + 1e-300)
    gap = float(lam[1] - lam[0]) if lam.size > 1 else np.inf
    info = {
        "converged": bool(np.isfinite(lam0) and resid <= 1e-10 * rscale),
        "iterations": 1,
        "grad_norm": resid,
        "spectrum": 0.5 * lam,     # the objective at each eigenvector: F is x^T A x / 2
        "eigen": {"n": n, "free": int(S.size), "linear": len(rows),
                  "dropped": dropped, "eliminated": eliminated if dropped else False,
                  "cond": float(smax / np.min(S[keep])),
                  "gap": gap, "scale": abs(lam0) + 1e-300},
    }
    return np.asarray(x, dtype=np.float64), info


def eigen_note(info) -> tuple[str, list]:
    """The witness note and caveat slugs for an eigen solve."""
    e = info["eigen"]
    what = ("the global optimum of the discretized problem" if not e["dropped"]
            else "the global optimum of a reduced problem")
    note = ("generalized eigensolve: the discrete quadratic forms are assembled "
            f"and the lowest eigenpair taken -- {what} ({e['n']} coefficients"
            + (f", {e['linear']} linear constraints projected out" if e["linear"] else "")
            + ")")
    caveats = []
    if e["dropped"]:
        how = ("the constraint cannot see them, so the objective was "
               "minimized over them as unconstrained" if e.get("eliminated")
               else "they carry real but norm-invisible content, so they "
               "were dropped from the basis (eliminating them disagreed "
               "with the full pencil)")
        note += (f"; the norm form has {e['dropped']} numerically null "
                 f"direction(s) (condition {e['cond']:.1e}): {how} -- an "
                 "approximation exactly where the discretization is "
                 "nearly degenerate")
        caveats.append("numerically null norm directions")
    if e["gap"] <= 1e-9 * e["scale"]:
        note += ("; the lowest eigenvalue is numerically degenerate -- the "
                 "reported state is one member of its eigenspace")
        caveats.append("degenerate ground eigenspace")
    return note, caveats
