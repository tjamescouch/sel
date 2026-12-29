# compile-program

specializes implicit shapes against sample data and lowers `.sel` files to a standalone Python module.

## flow

1. caller invokes `sel compile FILE... [-o OUT.py] [--data ...] [--strict]` or `compile_file(...)`.
2. [compiler](../components/compiler.md) concatenates the `.sel` files, auto-discovers `<first>.sel.yaml` when present, and builds a compile-time `Program` with the supplied sample `data`.
3. for each selection, [compiler](../components/compiler.md) runs solver setup once to discover implicit `?param` shapes, noise shapes, Chebyshev domains, and box bounds.
4. [compiler](../components/compiler.md) lowers modules, definitions, recurrences, iterated selections, min-max games, and selections into standalone functions inside `program(*, <data_params>, seed=0, samples=64, base_dir='.')`.
5. [compiler](../components/compiler.md) embeds the self-contained runtime helper prelude, appends a `__main__` `.npz` runner, and writes or prints the generated module.

## failure modes

- syntax error in `.sel` source or invalid `.sel.yaml` sidecar: raises `LexError`, `ParseError`, or `SelError` and exits `1`.
- definition uses an unlowered construct (`via root`, `via eigen`, `via grid`/`nelder`, top-level coupled recurrences, function-unknown `start`, or unsupported nested/game constraints) with `--strict` off: emits a `NotImplementedError` stub for that definition and lists it in the module docstring.
- definition uses an unlowered construct with `--strict` on: raises `CompileError` immediately and writes no output file.
- `DataSet` or `Corpus` instance passed directly in `data` instead of raw arrays or `.sel` loader calls: raises `CompileError` explaining how to construct it in `.sel`.
