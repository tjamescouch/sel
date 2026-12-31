# compiler

lowers `.sel` programs to standalone python modules that execute without importing `sel` at runtime and match interpreter results to machine precision [partial: constrained and bounded solves finish by different steps than the interpreter's; most differ by under `1e-9`, but a compiled solve can stop in a different local minimum, or short of one with `converged: False`].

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
- plain definitions evaluate bit for bit as in the interpreter, as all but one of those that compile and run in `conformance/suite.json` do
- unconstrained solves by the same method take the interpreter's steps
- a compiled solve by a deterministic method reports `converged: True` only where the gradient test passed, the constraints hold and a saddle was ruled out; `False` where a test failed; and `None`, with a note saying why, where a saddle could not be ruled out: a non-smooth objective, `float32`, more than 2,048 unknowns, or a curvature that could not be computed
- a tight constraint or bound with no multiplier blocks one side only: the search for a way down covers the cone it leaves, exactly while there are few such constraints, and a compiled constrained solve goes on from a saddle as the interpreter does
- a compiled solve's record carries a note and says when the interpreter would withhold a certificate [partial: `info["caveats"]` lists a non-smooth objective, a saddle check that did not decide, a lower point nearby, a flat tail, and an under-resolved integral; an unresolved Chebyshev series and a start that never moved are not reported]
- a program's names never change what it compiles to: every name the generated code adds starts with an underscore or is reserved, so none hides a variable of the program's; a program's name that is reserved or a Python keyword gets underscores until nothing else in the program has it, so two names never become one; the definitions of sel's own prelude read sel's built-in functions, whatever the program calls `min` or `sin`; a selection `x` beside a definition named `x_objective`, `x_init` or `x_solve` is refused by name
- `strict=True` raises `CompileError` on any uncompilable definition before writing output; `strict=False` emits explicit `NotImplementedError` stubs listed in the module docstring; a definition cycle, a recurrence without its base cases and a call of a number are refused as `sel` refuses them
