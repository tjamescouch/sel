# solvers

solves continuous selections (`argmin`, `argmax`, `min`, `max`), equation systems (`via root`), generalized symmetric eigenproblems (`via eigen`), and two-player min-max games, returning a `Witness` with convergence and curvature evidence.

## state

- strategy `Plan` parsed from `via` statements, sidecar `via` overrides, or explicit `run(..., via=...)` arguments
- flattened parameter slots, module weight trees, and Chebyshev polynomial bases (`disc u: cheb(N)` in 1d/2d/3d+) for function-space unknowns (`R -> R`, `0..L -> R`, `(0..1, 0..2) -> R`)
- precision-calibrated stopping tolerances (`FLOAT64` with `grad_tol = 1e-6`, `viol_tol = 1e-6`, curvature probe enabled; `FLOAT32` with `grad_tol = 1e-4`, `viol_tol = 1e-4`, curvature probe disabled)
- `Witness` records: solved `values`, `objective`, `violation`, `method`, `iterations`, `converged`, `grad_norm`, multi-start `starts` and `distinct` count, `curvature` verdict, `residuals`, `squares`, `spectrum`, `caveats`, and derived `certified` property

## capabilities

- choose a default solver when no `via` line is given (`newton` up to 400 unknowns or smooth unconstrained quadratics, `lbfgs` for larger problems, modules, or box bounds)
- optimize objectives with gradient and second-order methods (`newton`, `lsq`, `lbfgs`, `adam`, `sgd`, `diloco`, custom `rule(step)`), derivative-free methods (`grid`, `nelder`), solver chains (`via lbfgs(100) >> newton`, `via adam(...) >> diloco(eta, mu, H) workers K`), and multi-start `seeds 0..k`
- enforce box bounds via L-BFGS-B, equality constraints via KKT / augmented Lagrangian, and general inequality constraints via augmented Lagrangian escalation
- solve pure equality constraint systems with constant objective via damped Gauss-Newton (`via root`), diagnosing non-isolated roots or infeasible residuals
- solve quadratic Rayleigh-quotient and PDE variational problems with linear boundary constraints via dense generalized eigensolve (`via eigen`), returning the full discrete spectrum
- solve unconstrained two-player min-max saddle problems (`@[x] ^[y] ...`) via gradient descent-ascent (`gda`) or extragradient (`eg`)
- solve constrained or variable-bounded two-player min-max games [not-implemented: raises SelError when min-max binders carry st constraints or variable bounds]
- differentiate through smooth nested bilevel inner selections (implicit function theorem for unconstrained/equality-constrained inner solves, or unrolled inner steps) [partial: inequality constraints on unrolled inner solves, inner selections over module parameters, and multi-variable function unknowns in inner selections raise SelError]
- discretize function-space unknowns with non-Chebyshev bases or vector-valued function `start` expressions [not-implemented: only `cheb(...)` basis is supported; vector-valued function `start` requires coefficient starts]
- audit candidate solutions with two-scale second-order curvature probes (escaping saddle points when detected), Gauss-Legendre quadrature resolution doubling checks, Chebyshev tail decay checks, and non-smooth AST kink detection (`min`, `max`, `abs`, `relu`, `floor`, `mod`, `sign`, `select`, `topk`)
- certify float32 draft solves in float64 when configured with `dtype: f32` and `certify: f64`

## interfaces

exposes:
- `strategy_plan(ev, label, via, origin)` -> `Plan`
- `setup(ev, selection, plan, label)` -> problem bundle
- `Witness` (`w[var]`, `w.certified`, `w.fn(name, grid)`)

depends on:
- [frontend](frontend.md)
- [evaluator](evaluator.md)

## invariants

- `Witness.certified` is `True` only when `converged` is `True` (never `None` as in fixed-budget stochastic runs) and `caveats` is empty
- non-smooth objectives solved by gradient methods always record a non-smoothness caveat in `Witness.caveats` so `Witness.certified` is `False`
- on the 34-case `adversarial/suite.json` stress suite, solvers issue zero false convergence claims [partial: two known solver limits converge slowly and honestly report `NOT converged`: `long-chain` hits the 5,000-iteration `via lbfgs` limit on a 2,000-variable chain, and `overflow-one-step-away` hits the Newton step limit before 680 damped steps]
