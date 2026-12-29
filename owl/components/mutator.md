# mutator

rewrites `.sel` syntax trees under a seeded energy budget to produce nested dose-response ablation ladders for architecture and objective experiments.

## state

- immutable `Site` list of candidate ablations discovered in target definitions, each with `index`, `kind`, `where`, `text`, `cost`, syntax `path`, and conflict `removes` sub-paths
- ablation kinds and default costs: `drop_term` (`1.0`), `drop_stage` (`2.0`), `unrepeat` (`2.0`), `bypass` (`1.0`), `drop_constraint` (`1.0`), and optional `perturb` (`0.25`, off by default)
- seeded permutation order over non-conflicting `Site` edits

## capabilities

- enumerate valid ablation sites while preserving structural fields (`type`, `shape`, `index`, `domain`, `binds`, `decls`, `params`, `temp`, `options`), comparisons, exponents, repeat counts, and structural calls (`linspace`, `zeros`, `reshape`, `data`, `windows`, file loaders)
- spend a requested `energy` fraction (`0.0` to `1.0`) of total sequence cost to return a `Mutant` with canonical ascii `.source`, `.unicode`, unified `.diff`, and 12-hex-char SHA-256 `.id`
- generate monotonic dose-response ladders (`ladder(energies)`) and single-site ablations (`singles()`)
- filter candidate mutants through an optional `validate` predicate (`SelMutator.loads` for `sel.Program`, or `SelMutator.compiles` against a `sel2metal` binary)

## interfaces

exposes:
- `SelMutator(source, targets, kinds, costs, seed, bypassable, validate)`
- `SelMutator.mutate(energy)` -> `Mutant`
- `SelMutator.ladder(energies)` -> `list[Mutant]`
- `SelMutator.singles()` -> `list[Mutant]`

depends on:
- [frontend](frontend.md)

## invariants

- every `Mutant.source` produced by `SelMutator` parses cleanly back into a valid `.sel` syntax tree
- for a fixed seed, applied edits are nested prefixes: for `e1 < e2`, `mutate(e1).edits` is a prefix of `mutate(e2).edits`
