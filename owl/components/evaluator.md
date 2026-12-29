# evaluator

evaluates `.sel` expressions, discovers implicit tensor shapes and index bounds, streams datasets in bounded memory chunks, and manages `Program` state across solves, sweeps, refinements, and edits.

## state

- layered lexical environments: builtins, parsed prelude definitions, program globals (definitions, modules, external `data`), and a post-solve scope overlay holding published unknown values
- discovery slots for untyped decision parameters (`?w`), reparameterized noise draws, and index range probes (`Probe`)
- working precision (`float64` by default, or `float32` via `SEL_F32=1` / sidecar `dtype: f32`), dataset chunk size (`SEL_CHUNK` / sidecar `chunk`), and deterministic seed context
- optional strict-yaml sidecar configuration (`<file>.sel.yaml`) overriding `via`, `seed`, `chunk`, `dtype`, and `certify: f64` without modifying `.sel` source

## capabilities

- infer implicit index ranges from tensor dimensions and index offsets (`x[t+1]`, `s[t-1]`), raising `SelError` when unshifted dimensions disagree
- infer implicit summation over free indices on the right-hand side of indexed definitions (einstein summation)
- evaluate single and mutually coupled lag-$K$ recurrences (`s[t] = ... s[t-k]` with base cases `s[0] = ...`)
- evaluate recurrences over function values [not-implemented: raises SelError instructing caller to index a grid or discretize]
- evaluate selections nested inside coupled recurrences [not-implemented: raises SelError]
- load and cache relative path datasets via `text`, `csv`, `npz`, `images`, and named `corpus`, plus dataset transforms (`data`, `windows`, `vocab`, `train`, `test`, `inputs`, `targets`, `rows`, `classes`, `column`, `onehot`, `flat`, `standard`)
- stream expectations `E[(x, y) ~ D]` over large datasets in bounded row chunks, recomputing forward activations on the backward pass
- widen integer inputs smaller than 64 bits (`int8`/`16`/`32`, `uint8`/`16`/`32`) to 64-bit integers on ingest so arithmetic never wraps around silently
- run Cartesian hyperparameter/seed grids (`Program.sweep`), multi-resolution Chebyshev/quadrature convergence ladders (`Program.refine`), and syntax-tree definition replacements (`Program.edit`)

## interfaces

exposes:
- `Program(source, data, seed, samples, base_dir, config)` - constructs a live program session
- `load(path, data, seed, samples, config)` - loads one or more concatenated `.sel` files and auto-discovers `<first>.sel.yaml`
- `Program.run(name, via, start)` - solves selection `name`, publishes solved unknowns to the overlay scope, rebinds dependent definitions, and returns a `Witness`
- `Program.eval(expr)` / `Program[name]` / `Program.fn(name, grid)` - evaluates expressions or exports solved functions as python callables
- `Program.sweep(name, via, **axes)` -> `Sweep`
- `Program.refine(name, via, tol, **ladders)` -> `Refinement`
- `Program.edit(**replacements)` -> `Program`

depends on:
- [frontend](frontend.md)
- [solvers](solvers.md)

## invariants

- program definitions never read from the post-solve overlay scope, so a definition means the same thing before and after `Program.run`
- passing `data` for a name that the `.sel` source also defines emits a `SelWarning` stating that the definition shadows the data entry
- unknown keys or unknown selection names in a `.sel.yaml` sidecar raise `SelError` immediately rather than being ignored
