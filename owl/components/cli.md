# cli

command-line driver (`sel` / `python -m sel`) and syntax repl for formatting, running, compiling, configuring, and mutating `.sel` programs.

## state

- interactive REPL multiline buffer and active display mode set (`ascii`, `unicode`, `tree`, defaulting to `unicode`)
- parsed `--data` bindings from `.npz` archives and `k=v` scalar arguments

## capabilities

- run an interactive syntax REPL (`sel` with no arguments) with automatic line continuation and `:tree`, `:unicode`, `:ascii`, and `:quit` toggles [partial: parses and formats syntax trees only; live expression evaluation and witness plotting live in `sellab`]
- check and pretty-print `.sel` files in canonical ASCII (`sel FILE`), Unicode (`sel FILE --unicode`), or syntax-tree structure (`sel FILE --tree`)
- concatenate and solve `.sel` files (`sel run FILE... [NAME ...] [--data D.npz | --data k=v] [--via STRATEGY] [--show-all]`), printing solved `Witness` summaries and optional top-level tensor bindings
- compile `.sel` programs to standalone Python (`sel compile FILE... [-o OUT.py] [--data ...] [--strict]`)
- extract a `.sel.yaml` sidecar configuration scaffold from in-source `via` lines (`sel config FILE [--write]`), refusing to overwrite an existing `.sel.yaml`
- run syntax-tree ablations from the shell (`sel mutate FILE [--energy E | --ladder E1,E2 | --singles] [--diff]`)

## interfaces

exposes:
- `sel` / `python -m sel` console entrypoint

depends on:
- [frontend](frontend.md)
- [evaluator](evaluator.md)
- [compiler](compiler.md)
- [mutator](mutator.md)

## invariants

- in `sel run`, positional arguments after the first file are treated as additional program files only when they end in `.sel`, so selection names matching local filenames or directories still solve
- readable non-directory paths such as `/dev/stdin` and process-substituted pipes are accepted by `sel run`
- syntax, runtime, and compile errors exit with status `1`; invalid CLI arguments exit with status `2`
