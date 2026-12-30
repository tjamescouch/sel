# solve-selection

resolves strategy precedence, discovers implicit shapes, solves a named selection, runs certification audits, and updates downstream scope.

## flow

1. caller invokes `Program.run(name, via=..., start=...)` or `sel run FILE [name]`.
2. [evaluator](../components/evaluator.md) looks up `name` in program globals and verifies that it denotes a `Selection`.
3. [solvers](../components/solvers.md) resolves the active strategy `Plan` in precedence order: explicit `via=` argument, `<file>.sel.yaml` sidecar `via`, top-level `<name> via ...` statement from the definition's file, or solver defaults.
4. when `dtype: f32` and `certify: f64` are both enabled, a float32 draft `Program` solves first and hands its iterate to a float64 `Program` for single-point certification without moving the iterate.
5. [evaluator](../components/evaluator.md) runs discovery over the objective and `st` constraints to infer untyped `?param` shapes, Chebyshev domains, noise draw shapes, and implicit index bounds.
6. [solvers](../components/solvers.md) executes the solver (or `>>` solver chain across `seeds`), recording objective value, gradient norm, constraint violation, discrete spectrum, or inner bilevel witnesses.
7. [solvers](../components/solvers.md) runs post-solve audits (two-scale float64 curvature probe, quadrature doubling, Chebyshev tail decay, AST kink detection) to populate `Witness.caveats` and `Witness.certified`.
8. [evaluator](../components/evaluator.md) invalidates dependent definitions, publishes solved non-module unknowns to the post-solve overlay scope (unless shadowed by a global or builtin), and returns the `Witness`.

## failure modes

- target name is undefined or does not denote a `Selection`: raises `SelError` naming the target.
- implicit index extents conflict or an untyped `?param` shape cannot be inferred: raises `SelError` naming the expression and conflicting sizes.
- unsupported construct (constrained min-max game, non-Chebyshev `disc` basis, or inequality-constrained unrolled inner solve): raises `SelError` naming the construct rather than dropping constraints silently.
- solver hits its iteration cap, stalls above `grad_tol` or `viol_tol`, or lands on an unescaped saddle point: returns a `Witness` with `converged=False` and `certified=False`.
- the curvature at a stationary point is zero and a lower feasible point lies next to it (an inflection, `x^3` at 0): returns a `Witness` with `converged=False` and the caveat `a lower point nearby`.
- stationarity holds on a non-smooth objective or an under-resolved Chebyshev basis: returns a `Witness` with `converged=True`, non-empty `caveats`, and `certified=False`.
- doubling the quadrature moves the objective by more than `grad_tol * (1 + |f|)`: returns a `Witness` with `converged=False` and an under-resolved quadrature caveat.
