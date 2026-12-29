# compiler

lowers `.sel` programs to standalone, dependency-free executable python modules that reproduce interpreter execution without importing `sel` at runtime.

## state

- compile-time `Program` instance used once to discover implicit `?w` parameter shapes, noise draw shapes, and strategy plans against representative data
- symbol table (`Scope` / `Sym`) mapping `.sel` definitions, modules, recurrences, and selections to generated python identifiers
- `skipped` dictionary recording definitions that could not be compiled when `--strict` is off

## capabilities

- emit a single standalone file embedding the runtime helper prelude (`_prelude.py`) and `program(*, ..., seed=0, samples=64, base_dir='.')` returning a `SimpleNamespace` of compiled definitions
- emit `<name>`, `<name>_objective`, `<name>_init`, and `<name>_solve` for each compiled selection, keeping data-dependent bounds (`st x <= cap`), start values (`start x: a`), and solver arguments (`via sgd(lr, 5)`) live as expressions over runtime `program(...)` inputs rather than baking compile-time values
- lower function-space unknowns to Clenshaw evaluation over Chebyshev coefficient tensors, Gauss-Legendre integrals to `integrate` / `integrate_box`, single recurrences and `where`-scoped coupled recurrences to `lax.scan`, and iterated selections (`via adam(...) iterations N` or `via rule(step) steps N`) to `lax.scan`
- lower smooth nested bilevel selections (one typed tensor variable, unconstrained or equality-constrained) to implicit-function-theorem Newton/KKT solves (`solve_implicit` / `solve_kkt`) [partial: bare `@` inside expressions, variable bounds or inequalities on inner selections, multiple variables, and function unknowns in inner selections are not compiled]
- lower unconstrained two-player min-max games (`@[x: [...]] ^[y: [...]]`) via `gda` to `gda_scan` [partial: constraints in min-max games and inner min-max games inside expressions are not compiled]
- compile `via root`, `via eigen`, derivative-free `via grid` / `via nelder`, function-unknown `start` values, top-level coupled recurrences, and continuous `U(a, b)` draws [not-implemented: emits `NotImplementedError` stubs naming the reason by default, or raises `CompileError` when `--strict` is set]
- export compiled functions cleanly to StableHLO

## interfaces

exposes:
- `compile_source(source, data, base_dir, name, seed, samples, strict, config)` -> standalone source string
- `compile_file(path, data, out, samples, strict, config)` -> standalone source string (and writes `out` when provided)

depends on:
- [frontend](frontend.md)
- [evaluator](evaluator.md)
- [solvers](solvers.md)

## invariants

- compiled modules never import `sel` at runtime
- parameter initialization, minibatch draws, and reparameterized Gaussian draws derive deterministic keys from identical CRC-tagged context paths so compiled runs match interpreted `Program.run` to machine precision (`~1e-12` to `1e-15`), including stochastic training
- under `strict=True`, any uncompilable definition raises `CompileError` at compile time; under `strict=False`, uncompilable definitions emit explicit `NotImplementedError` stubs documented in the module docstring
