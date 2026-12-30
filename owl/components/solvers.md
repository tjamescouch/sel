# solvers

solves continuous selections (`argmin`, `argmax`, `min`, `max`), equation systems (`via root`), generalized symmetric eigenproblems (`via eigen`), and two-player min-max games, returning a `Witness` with convergence and curvature evidence.

## state

- resolved strategy `Plan` from explicit `run(..., via=...)`, `.sel.yaml` sidecar `via`, or in-source `<name> via ...` lines
- flattened decision-variable vectors, module parameter trees, and 1D/2D/3D+ Chebyshev spectral bases (`disc u: cheb(N)`) for function-space unknowns
- precision-calibrated tolerances (`float64`: `grad_tol = 1e-6`, `viol_tol = 1e-6`, curvature audit on; `float32`: `grad_tol = 1e-4`, `viol_tol = 1e-4`, curvature audit off unless `certify: f64`)
- `Witness`: solved `values`, `objective`, `violation`, `method`, `iterations`, `converged`, `grad_norm`, multi-start `starts`/`distinct`, `curvature` verdict, `residuals`, `squares`, `spectrum`, `caveats`, and derived `certified` boolean

## capabilities

- select default solvers automatically (`newton` up to 400 unknowns or smooth unconstrained quadratics; `lbfgs` for larger problems, module weights, or box bounds)
- optimize objectives via second-order and first-order solvers (`newton`, `lsq`, `lbfgs`, `adam`, `sgd`, `diloco`, custom `rule(step)`), derivative-free solvers (`grid`, `nelder`), chained schedules (`>>`), and multi-start `seeds 0..k`
- enforce box bounds via L-BFGS-B [partial: only when the method is `lbfgs`, named or chosen by default above 400 unknowns; under `newton` `sel` sends bounds through the augmented Lagrangian, which can overshoot them by up to `viol_tol`, while `sel compile` uses L-BFGS-B], equality constraints via KKT / augmented Lagrangian, and general inequality constraints via augmented Lagrangian penalty escalation
- solve pure equality systems via damped Gauss-Newton (`via root`), flagging non-isolated roots or infeasible residuals
- solve quadratic Rayleigh-quotient and PDE variational forms with linear boundary conditions via dense generalized eigensolve (`via eigen`), returning the discrete spectrum
- exploit sparse or block-structured Jacobian and Hessian graph coloring to scale second-order `newton`, `lsq`, `root`, and KKT `@` solves past $10^4$ coupled variables without $O(N^2)$ dense materialization [not-implemented: no sparsity is detected; `newton` forms dense Hessians up to 2,048 unknowns and takes matrix-free conjugate-gradient steps above, and `root` always forms a dense Jacobian]
- solve adaptive collocation / multiple-shooting ODE and SDE trajectory selections directly with defect-controlled time-mesh refinement [not-implemented: trajectory problems currently require fixed-degree `cheb(N)` spectral bases or fixed-step recurrences]
- solve unconstrained two-player min-max saddle problems (`@[x] ^[y] ...`) via gradient descent-ascent (`gda`) or extragradient (`extragradient`, or `eg`)
- check a game's answer for being a minimum in `x` and a maximum in `y`, and its objective for kinks, before certifying it [partial: the kinks not detected are those listed under non-smooth objectives below; a way out is missed where the curvature along it is under `1e-5` of that player's largest, so `g = @[x: [2]] ^[y: R] x[0]^2 - 1e-6 x[1]^2 - y^2` with `g via gda(0.05, 400)` is certified at the origin]
- solve constrained or variable-bounded two-player min-max games [not-implemented: raises `SelError` when min-max binders carry `st` constraints or bounds]
- differentiate through smooth nested bilevel selections via implicit-function-theorem KKT/Newton solves or unrolled inner steps [partial: inequality constraints on unrolled inner solves, inner selections over module parameters, and multi-variable function unknowns in inner selections raise `SelError`]
- discretize function-space unknowns with non-Chebyshev bases or vector-valued function `start` expressions [not-implemented: only `cheb(...)` is supported; vector-valued function starts require explicit coefficient tensors]
- audit solved iterates with two-scale float64 curvature probes (with saddle-escape retries), Gauss-Legendre quadrature doubling, Chebyshev tail decay checks, and AST non-smooth kink detection (`min`, `max`, `abs`, `relu`, `clip`, `floor`, `mod`, `sign`, `select`, `topk`, and the 1-norm) [partial: `select` and `topk` are not detected]
- re-evaluate float32 draft iterates in float64 for single-point certification when `dtype: f32` and `certify: f64` are active

## interfaces

exposes:
- `strategy_plan(ev, label, via, origin)` -> `Plan`
- `setup(ev, selection, plan, label)` -> problem bundle
- `Witness` (`w[var]`, `w.certified`, `w.fn(name, grid)`)

depends on:
- [frontend](frontend.md)
- [evaluator](evaluator.md)

## invariants

- `Witness.certified` is `True` if and only if `converged is True` and `caveats` is empty
- `certified` is a local claim about the discretised problem: stationary to `grad_tol * (1 + |f|)` or, where no descent is resolvable above the objective's own float64 noise, to `1e-4 * (1 + |f|)`, and never looser than `1e-3` in float64, feasible to `viol_tol`, and not seen to be a saddle; it never claims a global optimum
- a `grid` or `nelder` answer is certified on the search ending at a feasible, finite point, with no gradient evidence
- a `via root` answer is certified when every residual is within `viol_tol`, whether or not the root is isolated
- multi-start runs that reach different answers do not affect `certified`; the number of distinct answers is always shown beside it [partial: a printed `Witness` gives the number only when it is above 1, and compiled solves neither count nor show it]
- no feasible point near a certified answer has a lower objective, checked by an oracle independent of the solvers on 65 generated problems
- non-smooth objectives solved by gradient methods always record a non-smoothness caveat so `Witness.certified` is `False` [partial: kinks from `select`, `sort`, `topk` and the 2-norm, and any kink in a constraint, are not detected; `||[x - 1, 0]||` is certified at its kink]
- across all 34 pathological cases in `adversarial/suite.json`, solvers emit zero false convergence claims; the two they cannot solve within their step caps, `long-chain` and `overflow-one-step-away`, report `converged=False`
