# constraints

stack, frozen language surface, cross-backend parity, and numerical honesty rules for `sel`.

## stack

- Python 3.10 or newer
- runtime dependencies: `jax>=0.6`, `numpy`, `scipy` (zero PyYAML or other third-party runtime packages)
- every pull request passes the conformance suite and the subscript checks on Python 3.10 with `jax==0.6.0`
- optional dependencies: `pandas` for string/categorical `csv` columns, `pillow` for `images(...)`, `pytest` for test execution

## frozen language surface

> The language surface is frozen in `LANGUAGE.json` (`"language": 3`); never add, remove, or rename a keyword, operator, AST node field, builtin, prelude definition, solver, `via` option, config setting, or data loader without explicit maintainer approval, bumping `LANGUAGE` in `tools/language_surface.py`, and coordinating across `sel`, `sel2metal`, and `sel2rtl`.

- verify `python3 tools/language_surface.py` exits `0` on every change
- add missing mathematical expressiveness to the language across all three backends rather than working around it in one backend

## cross-backend parity

- treat any language or semantic change as unfinished until matching cases in `conformance/suite.json` pass across `sel` (interpreter and `sel compile`), `sel2metal` (Metal, CUDA, WebGPU, CPU, WASM), and `sel2rtl` (Verilog)
- record every backend gap explicitly in that backend's gap manifest or refusal table; a refusal is never counted as numerical parity
- state explicitly whenever a hardware-specific backend (such as NVIDIA CUDA) could not be executed

## numerical honesty and safety

- refuse unsupported constructs with `SelError` or `CompileError` naming the construct; never silently drop a constraint, bound, or `via` option
- never set `Witness.certified == True` on fixed-budget stochastic runs (`converged is None`) or when any caveat (non-smooth objective under a gradient solver, unresolved Chebyshev tail, under-resolved quadrature, grid boundary hit) is present
- never claim curvature certification in `float32` unless re-evaluated in `float64` via `certify: f64` [partial: unconstrained gradient-based float32 solves are never certified alone, but constrained, bounded, root and derivative-free ones are, with no float64 check]
- widen integer arrays narrower than 64 bits to 64-bit signed integers on ingest so arithmetic never wraps around silently
- keep syntax entrypoints (`tokenize`, `parse`, `parse_expr`, `to_ascii`, `to_unicode`, `dump`) free of eager numerical-runtime imports so syntax tooling runs without initializing XLA or GPU devices
