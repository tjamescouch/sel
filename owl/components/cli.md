# cli

command-line entry point (`sel` / `python -m sel`) and interactive repl for formatting, running, compiling, configuring, and mutating `.sel` programs.

## state

- interactive repl multiline buffer and display mode set (`ascii`, `unicode`, `tree`, defaulting to `unicode`)
- parsed `--data` dictionary from `.npz` archives and `k=v` scalar flags

## capabilities

- start an interactive syntax repl (`sel` with no arguments) supporting automatic line continuation and `:tree`, `:unicode`, `:ascii`, and `:quit` toggles [partial: the repl parses and formats syntax trees only; it does not evaluate expressions or solve selections interactively]
- check and pretty-print `.sel` files in canonical ascii (`sel FILE`), unicode (`sel FILE --unicode`), or syntax-tree dump (`sel FILE --tree`)
- concatenate and execute one or more `.sel` files (`sel run FILE... [NAME ...] [--data D.npz | --data k=v] [--via STRATEGY] [--show-all]`), printing each solved selection's `Witness` and optionally all top-level tensor bindings
- compile `.sel` files to standalone python (`sel compile FILE... [-o OUT.py] [--data ...] [--strict]`)
- extract a `.sel.yaml` sidecar configuration scaffold from a program's `via` lines (`sel config FILE [--write]`), refusing to overwrite an existing `.sel.yaml`
- run syntax-tree ablations from the command line (`sel mutate FILE [--energy E | --ladder E1,E2 | --singles] [--diff]`)

## interfaces

exposes:
- `sel` / `python -m sel` console script (`sel.__main__:main`)

depends on:
- [frontend](frontend.md)
- [evaluator](evaluator.md)
- [compiler](compiler.md)
- [mutator](mutator.md)

## invariants

- in `sel run`, arguments after the first file are treated as additional `.sel` program files only when they end with `.sel`, so selection names colliding with directory or file names still solve
- readable non-directory paths such as `/dev/stdin` and process-substituted pipes are accepted by `sel run`
- syntax, runtime, and compile errors exit with status `1`; invalid CLI usage exits with status `2`
