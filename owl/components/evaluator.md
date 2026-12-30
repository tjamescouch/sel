# evaluator

evaluates `.sel` expressions, discovers implicit tensor shapes and index bounds, streams datasets in bounded memory chunks, and manages live `Program` state across solves, sweeps, refinements, and edits.

## state

- layered lexical scopes: builtins, prelude definitions, program globals (definitions, modules, external `data`), and a post-solve overlay scope holding published unknown values
- discovery probes for untyped `?param` shapes, reparameterized noise draws, and implicit index bounds
- working precision (`float64` default, or `float32` via `SEL_F32=1` / sidecar `dtype: f32`), dataset chunk size (`SEL_CHUNK` / sidecar `chunk`), and deterministic RNG seed context
- optional `<file>.sel.yaml` sidecar configuration overriding `via`, `seed`, `chunk`, `dtype`, and `certify: f64` without editing `.sel` source

## capabilities

- infer implicit index bounds from tensor dimensions and index shifts (`x[t+1]`, `s[t-1]`), raising `SelError` when unshifted extents disagree
- refuse a constant index, a slice, or an index shifted by a constant that runs outside its axis, and any subscript that is not a whole number
- raise an error naming the axis when a computed index (`v[2 i]`, `v[idx[i]]`) falls outside it, in every backend; never return the nearest entry in its place; the same holds for the column of `column(A, j)`, the label of `xent(z, k)` and a NaN rounded by `floor` [partial: `sel` and `sel compile` raise, but `sel` misses some where the objective holds a derivative of an average over more rows than one chunk; `sel2metal run` raises on every backend, before running where the values are known and at the answer where they depend on an unknown; `sel2metal emit` refuses a program whose subscripts it cannot prove in range; `sel2rtl` refuses every computed subscript out of range in the conformance suite; `sel2metal` and `sel2rtl` are unchecked on the other three]
- sum implicitly over free indices appearing only on the right-hand side of an indexed definition (Einstein summation)
- evaluate single and mutually coupled lag-$K$ recurrences (`s[t] = ... s[t-k]` with base cases `s[0] = ...`), plus deterministic integer random streams (`rng`, `rngstep`, `rngunit`)
- evaluate recurrences whose state values are continuous functions [not-implemented: raises `SelError` instructing the caller to discretize or index a grid]
- evaluate selections nested inside coupled recurrences [not-implemented: raises `SelError`]
- load relative-path datasets via `text`, `csv`, `npz`, `images`, and named `corpus`, alongside dataset transforms (`data`, `windows`, `vocab`, `train`, `test`, `inputs`, `targets`, `rows`, `classes`, `column`, `onehot`, `flat`, `standard`)
- stream dataset expectations `E[(x, y) ~ D]` in bounded row chunks, recomputing forward activations during reverse-mode differentiation
- execute Cartesian hyperparameter/seed sweeps (`Program.sweep`), multi-resolution Chebyshev and quadrature convergence ladders (`Program.refine`), and AST definition replacements (`Program.edit`)

## interfaces

exposes:
- `Program(source, data, seed, samples, base_dir, config)` - live program session
- `load(path, data, seed, samples, config)` - loads one or more concatenated `.sel` files and auto-discovers `<first>.sel.yaml`
- `Program.run(name, via, start)` - solves selection `name`, updates the post-solve overlay, and returns a `Witness`
- `Program.eval(expr)` / `Program[name]` / `Program.fn(name, grid)` - evaluates expressions or exports solved functions as callables
- `Program.sweep(name, via, **axes)` -> `Sweep`
- `Program.refine(name, via, tol, **ladders)` -> `Refinement`
- `Program.edit(**replacements)` -> `Program`

depends on:
- [frontend](frontend.md)
- [solvers](solvers.md)

## invariants

- program definitions never read from the post-solve overlay scope, preserving referential transparency before and after `Program.run`
- passing `data` for a symbol also defined in `.sel` source emits a `SelWarning` stating that the definition shadows the data entry
- unknown keys or unknown selection names in a `.sel.yaml` sidecar raise `SelError` immediately
