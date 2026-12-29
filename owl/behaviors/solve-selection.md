# solve-selection

end-to-end execution of a named selection from `.sel` source and input data to a certified `Witness` and updated program scope.

## flow

1. caller invokes `Program.run(name, via=..., start=...)` or `sel run FILE [name]`.
2. [evaluator](../components/evaluator.md) looks up `name` in program globals and verifies that it denotes a `Selection`.
3. [solvers](../components/solvers.md) resolves the active strategy `Plan` in strict precedence order: explicit `via=` argument, `<file>.sel.yaml` sidecar `via` entry, top-level `<name> via ...` statement matching the definition's origin, or solver defaults.
4. if `dtype: f32` and `certify: f64` are both active, a float32 draft `Program` solves the selection first and passes its iterate to the float64 `Program` for single-point certification without moving the iterate.
5. [evaluator](../components/evaluator.md) runs discovery passes over the selection body and `st` constraints to infer untyped `?param` shapes, Chebyshev function-space domains (`disc u: cheb(N)` or integral bounds), reparameterized noise shapes, and implicit index ranges.
6. [solvers](../components/solvers.md) dispatches the problem bundle to the chosen solver (or `>>` solver chain across `seeds`), tracking objective value, gradient norm, constraint violation, spectrum, or inner bilevel witnesses.
7. [solvers](../components/solvers.md) runs post-solve audits (two-scale curvature probe in float64, quadrature doubling check, Chebyshev tail decay check, non-smooth AST kink check) and populates `Witness.caveats` and `Witness.certified`.
8. [evaluator](../components/evaluator.md) invalidates and rebinds any top-level definitions downstream of `name`, publishes solved non-module unknowns into the post-solve overlay scope (unless shadowed by an existing global or builtin), and returns the `Witness`.

## failure modes

- target name is undefined or does not evaluate to a `Selection`: raises `SelError` naming the target.
- implicit index ranges disagree across unshifted tensor accesses or `?param` shape cannot be inferred: discovery raises `SelError` with the offending expression and conflicting sizes.
- unsupported construct (such as constraints on a min-max game, non-Chebyshev `disc` basis, or inequality-constrained unrolled inner solve): raises `SelError` naming the construct rather than dropping the constraint or approximating silently.
- solver hits iteration limit, stalls short of `grad_tol`, violates constraints above `viol_tol`, or lands on a saddle point that survives escape retries: returns a `Witness` with `converged=False`, `certified=False`, and `reason` / `note` explaining why.
- gradient test passes on a non-smooth objective or under-resolved Chebyshev/quadrature discretization: returns a `Witness` with `converged=True`, non-empty `caveats`, and `certified=False`.
