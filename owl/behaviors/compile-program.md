# compile-program

lowers one or more `.sel` source files and representative sample data into a standalone executable python file.

## flow

1. caller invokes `sel compile FILE... [-o OUT.py] [--data ...] [--strict]` or `compile_file(...)`.
2. [compiler](../components/compiler.md) concatenates the `.sel` files, auto-discovers `<first>.sel.yaml` if present, and constructs a compile-time `Program` with the supplied sample `data`.
3. for each selection, [compiler](../components/compiler.md) runs `setup` once in the compile-time `Program` to discover implicit `?param` shapes, noise shapes, Chebyshev domains, and box bounds.
4. [compiler](../components/compiler.md) lowers modules, top-level definitions, recurrences, iterated selections, min-max games, and selections into standalone functions inside `program(*, <data_params>, seed=0, samples=64, base_dir='.')`.
5. [compiler](../components/compiler.md) prepends the self-contained runtime helper prelude (`_prelude.py`), appends a `__main__` CLI runner accepting an optional `.npz` path, and writes or prints the generated source.

## failure modes

- syntax error in `.sel` source or invalid `.sel.yaml` sidecar: raises `LexError`, `ParseError`, or `SelError` and exits with status `1`.
- definition uses a construct not yet lowered by the compiler (`via root`, `via eigen`, `via grid`/`nelder`, top-level coupled recurrences, function-unknown `start`, or unsupported nested/game constraints) with `--strict` off: unwinds partial code for that definition, emits a `NotImplementedError` stub under its exported names, and lists the skipped definition in the generated module docstring.
- definition uses an uncompilable construct with `--strict` on: raises `CompileError` immediately and writes no output file.
- `DataSet` or `Corpus` object passed directly in `data` dict instead of raw arrays or `text(...)`: raises `CompileError` instructing how to construct it in `.sel`.
