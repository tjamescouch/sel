# mutator

rewrites `.sel` syntax trees under a seeded energy budget to generate nested dose-response ablation ladders for architecture and objective experiments.

## state

- candidate ablation sites discovered across target definitions, each carrying ablation kind, location, cost, AST path, and conflicting sub-paths
- ablation kinds and default costs: `drop_term` (`1.0`), `drop_stage` (`2.0`), `unrepeat` (`2.0`), `bypass` (`1.0`), `drop_constraint` (`1.0`), and optional `perturb` (`0.25`, off by default)
- seeded permutation over non-conflicting site edits

## capabilities

- enumerate valid ablation sites while preserving types, shapes, index domains, binders, comparisons, exponents, repeat counts, and structural calls (`linspace`, `zeros`, `reshape`, `data`, `windows`, dataset loaders)
- spend a requested `energy` fraction (`0.0` to `1.0`) of total sequence cost to emit a `Mutant` containing canonical ASCII `.source`, `.unicode`, unified `.diff`, and 12-hex-char SHA-256 `.id`
- build monotonic dose-response ladders (`ladder(energies)`) and single-site ablations (`singles()`)
- filter candidate mutants through an optional validator (`SelMutator.loads` for `sel.Program` or `SelMutator.compiles` against `sel2metal`)

## interfaces

exposes:
- `SelMutator(source, targets, kinds, costs, seed, bypassable, validate)`
- `SelMutator.mutate(energy)` -> `Mutant`
- `SelMutator.ladder(energies)` -> `list[Mutant]`
- `SelMutator.singles()` -> `list[Mutant]`

depends on:
- [frontend](frontend.md)

## invariants

- every `Mutant.source` parses back into a valid `.sel` syntax tree
- for a fixed seed and `e1 < e2`, `mutate(e1).edits` is a strict prefix of `mutate(e2).edits`
