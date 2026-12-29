# constraints

global stack, language-surface, cross-backend parity, and numerical safety rules for `sel`.

## stack

- python 3.10 or newer
- runtime dependencies: `jax>=0.6`, `numpy`, `scipy` (no pyyaml or other third-party runtime dependencies)
- optional dependencies: `pandas` for string/categorical `csv` columns, `pillow` for `images(...)`, `pytest` for test execution

## frozen language surface

> The language surface is frozen in `LANGUAGE.json` (`"language": 3`); never add, remove, or rename a keyword, operator, AST node field, builtin, prelude definition, solver, `via` option, config setting, or data loader without explicit maintainer approval, bumping `LANGUAGE` in `tools/language_surface.py`, and coordinating across `sel`, `sel2metal`, and `sel2rtl`.

- verify `python3 tools/language_surface.py` passes on every change
- when a program needs something `sel` cannot express, add it to the language across all three backends rather than working around it in one backend

## cross-backend parity

- treat a language or semantic change as unfinished until it passes matching cases in `conformance/suite.json` across `sel` (interpreter and `sel compile`), `sel2metal` (Metal, CUDA, WebGPU, CPU/WASM), and `sel2rtl` (Verilog)
- record any backend gap honestly in that backend's gap list or refusal table; a refusal is not parity
- state explicitly whenever a hardware-specific backend (such as NVIDIA CUDA) could not be run

## numerical honesty and safety

- refuse unsupported constructs by raising `SelError` or `CompileError` naming the construct; never silently drop a constraint, bound, or `via` option
- never claim `Witness.certified == True` on stochastic fixed-budget runs (`converged is None`) or when any caveat (non-smooth objective under a gradient solver, unresolved Chebyshev basis, under-resolved quadrature, grid boundary hit) is present
- never claim curvature certification in `float32` unless re-evaluated in `float64` via `certify: f64`
- widen integer arrays narrower than 64 bits to `int64` on ingest to prevent silent modular wraparound
- keep `sel` top-level syntax imports (`tokenize`, `parse`, `parse_expr`, `to_ascii`, `to_unicode`, `dump`) lazy with respect to `jax` so syntax tooling runs without initializing a GPU/XLA runtime
