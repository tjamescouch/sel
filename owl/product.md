# sel

a mathematical language where optimization, root-finding, eigenproblems, and machine-learning models are written as selections (`@`, `@+`, `_`, `^`, `%`) with optional `via` solver strategies and solved to certified witnesses.

## components

- [frontend](components/frontend.md) - utf-8 lexer, glue-sensitive pratt parser, syntax tree, and canonical ascii/unicode printers
- [evaluator](components/evaluator.md) - lazy tensor evaluator, shape and index-range discovery, dataset streaming, and program session api
- [solvers](components/solvers.md) - continuous optimization, root-finding, eigenproblem, and saddle-point solvers with witness certification
- [compiler](components/compiler.md) - standalone python emitter reproducing interpreter semantics and rng streams without runtime `sel` imports
- [mutator](components/mutator.md) - seeded energy-budgeted syntax-tree ablation engine for nested dose-response program variants
- [cli](components/cli.md) - command-line runner, syntax repl, standalone compiler driver, sidecar config generator, and mutator interface

## behaviors

- [solve-selection](behaviors/solve-selection.md) - resolves strategy precedence, discovers shapes, solves a selection, and certifies its witness
- [compile-program](behaviors/compile-program.md) - discovers implicit shapes against representative data and emits standalone executable source
- [verify-conformance](behaviors/verify-conformance.md) - checks the frozen language surface and cross-compiler conformance and adversarial suites

## constraints

see [constraints.md](constraints.md)
