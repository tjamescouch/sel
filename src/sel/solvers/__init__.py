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
# single-sourced in _prelude (the compiler inlines the same file);
# re-exported here because the witness verdict is part of the solver API
from .._prelude import curvature_verdict  # noqa: F401
from .plan import (  # noqa: F401
    FREE_METHODS,
    GRADIENT_METHODS,
    Plan,
    SADDLE_METHODS,
    SELECTING,
    STOCHASTIC,
    _ANY_ORIGIN,
    _plan_env,
    describe,
    strategy_plan,
)
from .problem import (  # noqa: F401
    Group,
    KINKED,
    Problem,
    _bound_target,
    _mentions,
    _set_start,
    apply_module_start,
    apply_start,
    bound_rows,
    check_disc,
    box_bounds,
    call_bodies,
    collect_params,
    collocate,
    declare,
    find_domain,
    find_domain_n,
    is_quadratic,
    is_saddle,
    nonsmooth_parts,
    residual,
    setup,
    type_shape,
)
from .methods import (  # noqa: F401
    HESSIAN_BLOCK,
    NEWTON_DENSE_MAX,
    _first_order,
    _hessian_blocks,
    _hessian_fn,
    _prepare_first_order,
    _prepare_lbfgs,
    _prepare_newton,
    adam,
    constrained,
    derivative_free,
    grad_converged,
    lbfgs,
    newton,
    scheduled_lr,
    sgd,
)
from .rules import (  # noqa: F401
    make_rule_solver,
    rule_apply,
    rule_arity,
)
from .solve import (  # noqa: F401
    BoundFn,
    _DEPTH,
    _independent_of_trace,
    _solve,
    _solve_differentiable,
    _solve_plan,
    maybe_jit,
    solve,
    solve_differentiable,
    solve_saddle,
    solve_unrolled,
)
