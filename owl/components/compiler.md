# compiler

lowers `.sel` programs to standalone python modules that execute without importing `sel` at runtime and match interpreter results to machine precision [partial: constrained and bounded solves finish by different steps than the interpreter's; most differ by under `1e-9`, but a compiled solve can stop at a different point and still report `converged: True`: `f = @[x: [2]] x[0] x[1] st x[0]^2 + x[1]^2 <= 1, x[0] >= 0` gives -0.5 in `sel` and stops at the origin, objective 0, when compiled].

## state

- compile-time `Program` session run once against representative sample data to discover `?param` shapes, noise shapes, Chebyshev domains, and solver plans
- lexical symbol map translating `.sel` definitions, modules, order-independent `where` bindings, recurrences, and selections to generated functions
- skipped-definition ledger recording constructs not lowered when `strict=False`

## capabilities

- emit a single standalone `.py` module embedding the runtime helper prelude and `program(*, ..., seed=0, samples=64, base_dir='.')` returning a namespace of evaluated definitions and witnesses
- emit `<name>`, `<name>_objective`, `<name>_init`, and `<name>_solve` for each compiled selection while keeping data-dependent bounds (`st x <= cap`), start values (`start x: a`), and solver arguments (`via sgd(lr, 5)`) live as runtime expressions
- lower Chebyshev function unknowns to Clenshaw evaluation, integrals to Gauss-Legendre quadrature, single and `where`-scoped coupled recurrences (regardless of definition order inside `where`) to `lax.scan`, and iterated selections (`iterations N` / `steps N`) to `lax.scan`
- lower smooth single-tensor unconstrained or equality-constrained inner bilevel selections to implicit-function-theorem Newton/KKT solves [partial: bare `@` inside expressions, variable bounds or inequalities on inner selections, multi-tensor inner unknowns, and inner function unknowns are not compiled]
- lower unconstrained two-player min-max games (`@[x: [...]] ^[y: [...]]`) via `gda` [partial: constrained min-max games and inner min-max games inside expressions are not compiled]
- compile `via root`, `via eigen`, derivative-free `via grid` / `via nelder`, function-unknown `start` expressions, top-level coupled recurrences, and continuous `U(a, b)` draws [not-implemented: emits `NotImplementedError` stubs naming the construct when `strict=False`, or raises `CompileError` when `strict=True`]
- export compiled functions cleanly to StableHLO

## interfaces

exposes:
- `compile_source(source, data, base_dir, name, seed, samples, strict, config)` -> standalone Python source string
- `compile_file(path, data, out, samples, strict, config)` -> standalone Python source string (writing `out` when supplied)

depends on:
- [frontend](frontend.md)
- [evaluator](evaluator.md)
- [solvers](solvers.md)

## invariants

- generated modules never import `sel` at runtime
- parameter initialization, minibatch sampling, and Gaussian draws derive deterministic RNG keys from identical CRC-tagged context paths so compiled outputs match `Program.run` within `1e-12` to `1e-15`, including stochastic training
- plain definitions evaluate bit for bit as in the interpreter, as all but one of those that compile and run in `conformance/suite.json` do [partial: a slice with a negative end compiles to an empty array, as `c = v[-3..-1]` in `values/indexing` does, and an explicit range that a shifted index overruns (`a[i: 0..2] = v[i+1]` on 3 entries) repeats the last entry instead of raising]
- unconstrained solves by the same method take the interpreter's steps
- a compiled solve reports `converged` and a note, and its record says when the interpreter would withhold a certificate [not-implemented: the record has no caveats, so a kinked objective reads `converged: True` with nothing about the kink]
- `strict=True` raises `CompileError` on any uncompilable definition before writing output; `strict=False` emits explicit `NotImplementedError` stubs listed in the module docstring [partial: four constructs pass `strict=True` and then fail or mislead when run: calling a solved function by its selection's name (`g(0.5)`) raises `TypeError`, a selection that differentiates through a `via root` selection stops at a wrong point with `converged: False`, cyclic definitions and a recurrence without a base case raise `RecursionError`, and calling a number raises a bare `TypeError`]
