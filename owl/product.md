# sel

a small mathematical language where optimization and machine-learning problems are written as selections (`@`, `@+`, `_`, `^`, `%`) with optional `via` solver strategies and solved to certified witnesses.

## components

- [frontend](components/frontend.md) - utf-8 lexer, glue-sensitive pratt parser, syntax tree, and canonical ascii/unicode printers
- [evaluator](components/evaluator.md) - lazy tensor evaluator, shape and index-range discovery, dataset streaming, and program api
- [solvers](components/solvers.md) - continuous optimization, root-finding, eigenproblem, and saddle-point solvers with witness certification
- [compiler](components/compiler.md) - lowers `.sel` programs to standalone dependency-free python modules with deterministic rng parity
- [mutator](components/mutator.md) - energy-budgeted syntax-tree ablation engine for nested dose-response program variants
- [cli](components/cli.md) - command-line runner, interactive repl, compiler driver, sidecar config generator, and mutator interface

## behaviors

- [solve-selection](behaviors/solve-selection.md) - resolves strategy precedence, discovers shapes, optimizes a selection, and certifies its witness
- [compile-program](behaviors/compile-program.md) - specializes implicit shapes against sample data and emits standalone executable source
- [verify-conformance](behaviors/verify-conformance.md) - checks frozen language surface and cross-compiler conformance and adversarial suites

## constraints

see [constraints.md](constraints.md)
