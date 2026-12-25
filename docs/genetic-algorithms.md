# Genetic Algorithms & Evolutionary Program Search in SEL

Because every Selection Calculus (`.sel`) program is a compact, declarative syntax tree whose inner optimization loop compiles natively to JAX (`sel compile`) or standalone Metal / CUDA kernels ([`sel2metal`](https://github.com/tjamescouch/sel2metal)), `.sel` separates **outer architectural search** from **inner parameter fitting**.

With `sel.SelMutator` ([`src/sel/mutator.py`](../src/sel/mutator.py)), a `.sel` file becomes an evolvable genome: outer genetic operators mutate and recombine the AST, while inner solvers (`lbfgs`, `newton`, `adam`, or `adam >> diloco`) fit each candidate's continuous parameters and return an objective on held-out data.

---

## 1. Genomes, Sites, and Validity Gates

Given a starting `.sel` super-program, `SelMutator(source)` walks the parsed AST (`sel.nodes`) and indexes every admissible edit into an ordered tuple `m.sites` of `Site` objects:

| Kind | AST Rewrite | Default Cost | Enabled by Default |
| --- | --- | --- | --- |
| `drop_term` | `a + b -> a` or `b` (`a - b -> a` or `-b`) | `1.0` | Yes |
| `drop_stage` | `f >> g -> f` or `g` (including `via adam(...) >> diloco(...)`) | `2.0` | Yes |
| `unrepeat` | `block ** NL -> block` | `2.0` | Yes |
| `bypass` | `relu(x) -> x` (for activation / norm / clip primitives in `BYPASSABLE`) | `1.0` | Yes |
| `drop_constraint` | `... st c1, c2 -> ... st c1` | `1.0` | Yes |
| `perturb` | `0.001 -> 0.002` or `0.0005` (positive non-integer numeric literals) | `0.25` | Opt-in (`kinds=(..., "perturb")`) |

Shapes, index lists, ranges, binders, comparisons, exponents, repeat counts, and module-constructor arguments are frozen automatically so structural invariants stay intact. You can further restrict search with `targets=("attn", "ffn", "net", "fit")` and `protect=("pos", "M", "Dtr", "Dte")`.

### Two Built-In Validity Filters

Every tree rewrite parses back to its exact AST, and every `Mutant` carries a 12-hex SHA-256 content hash (`mutant.id`) so an evolutionary loop never evaluates duplicate phenotypes twice. To filter out mutants whose dropped stages break tensor shapes at build time, pass `validate=`:

- **Interpreter / JAX validation:** `validate=SelMutator.loads(data=train_data, probe="fit")`
- **Native `sel2metal` validation:** `validate=SelMutator.compiles("sel2metal", data_npz="train.npz", entry="fit")`

---

## 2. Complete Evolutionary Loop (Subset Genomes, Uniform Crossover & MDL Fitness)

Over a fixed super-program `src`, an individual's genome is any clash-free subset of `m.sites`, compiled deterministically via `m.mutate_sites(genome)`. Scoring held-out loss minus a small simplicity bonus $`\alpha \cdot \text{cost}`$ evolves Minimal Description Length (MDL) `.sel` programs—pruning redundant layers, residual branches, regularizers, or solver stages while tuning continuous hyperparameters:

```python
from __future__ import annotations

import random
import numpy as np
import sel
from sel import SelMutator

SUPER_PROGRAM = """
Dtr = data(Xtr, Ytr)
Dte = data(Xte, Yte)

layer(d) ? W1[d, d], b1[d], W2[d, d], b2[d] = \\x. x + W2 tanh(W1 norm(x) + b1) + b2
net = layer(4) >> layer(4)

fit = @ E[(x, y) ~ Dtr] ||net(x) - y||^2 + 0.01 * ||net(x)||^2
fit via adam(0.02, 200) batch 32

val_loss = E[(x, y) ~ Dte] ||net(x) - y||^2
"""


def clash_free(sites: list[sel.Site]) -> tuple[sel.Site, ...]:
    """Keep a deterministic, non-overlapping subset of AST edit sites."""
    chosen: list[sel.Site] = []
    for s in sites:
        clashes = any(
            s.path == prev.path
            or any(s.path[: len(r)] == r for r in prev.removes)
            or any(prev.path[: len(r)] == r for r in s.removes)
            or any(
                r1[: len(r2)] == r2 or r2[: len(r1)] == r1
                for r1 in s.removes
                for r2 in prev.removes
            )
            for prev in chosen
        )
        if not clashes:
            chosen.append(s)
    return tuple(sorted(chosen, key=lambda x: x.index))


def evolve_sel_program(
    source: str,
    data: dict,
    *,
    pop_size: int = 12,
    generations: int = 6,
    mdl_bonus: float = 0.002,
    seed: int = 0,
) -> tuple[float, sel.Mutant]:
    rng = random.Random(seed)
    mutator = SelMutator(
        source,
        protect=("Dtr", "Dte", "val_loss"),
        kinds=("drop_term", "drop_stage", "bypass", "perturb"),
        validate=SelMutator.loads(data=data),
    )

    cache: dict[str, float] = {}

    def fitness(genome: tuple[sel.Site, ...]) -> float:
        try:
            mut = mutator.mutate_sites(genome)
        except ValueError:
            return float("inf")
        if mut.id not in cache:
            try:
                prog = sel.Program(mut.source, data=data, seed=seed)
                prog.run("fit")
                held_out = float(np.asarray(prog["val_loss"]))
                # Lower is better: reward held-out accuracy and structural parsimony
                cache[mut.id] = held_out - mdl_bonus * mut.cost
            except Exception:
                cache[mut.id] = float("inf")
        return cache[mut.id]

    # Seed generation 0 across the energy spectrum (including the unmutated baseline)
    population: list[tuple[sel.Site, ...]] = [()]
    for i in range(1, pop_size):
        e = rng.uniform(0.05, 0.5)
        population.append(mutator.mutate(e, seed=seed + i).edits)

    for _ in range(generations):
        ranked = sorted(((fitness(g), g) for g in population), key=lambda pair: pair[0])
        elites = [g for score, g in ranked[: max(2, pop_size // 3)] if np.isfinite(score)]
        if len(elites) < 2:
            elites = [()] * 2

        next_gen = list(elites[:2])  # elitism
        while len(next_gen) < pop_size:
            pa, pb = rng.sample(elites, 2)
            # Uniform AST-site crossover: preserve shared edits, sample symmetric difference
            shared = [s for s in pa if s in pb]
            sym_diff = [s for s in set(pa) ^ set(pb) if rng.random() < 0.5]
            child = list(shared) + sym_diff
            # Point mutation: flip a random site on or off
            if mutator.sites and rng.random() < 0.4:
                s = rng.choice(mutator.sites)
                child = [x for x in child if x != s] if s in child else child + [s]
            rng.shuffle(child)
            next_gen.append(clash_free(child))
        population = next_gen

    best_score, best_genome = min(((fitness(g), g) for g in population), key=lambda pair: pair[0])
    return best_score, mutator.mutate_sites(best_genome)


if __name__ == "__main__":
    rng_np = np.random.default_rng(42)
    X = rng_np.normal(size=(96, 4))
    Y = np.tanh(X) + 0.02 * rng_np.normal(size=(96, 4))
    dataset = {"Xtr": X[:64], "Ytr": Y[:64], "Xte": X[64:], "Yte": Y[64:]}

    score, winner = evolve_sel_program(SUPER_PROGRAM, dataset)
    print(f"Winner {winner.id} (score={score:.5f}, cost={winner.cost:g}):")
    print(winner.diff or "(baseline unchanged)")
```

---

## 3. Native GPU & Distributed Island Evaluation (`sel2metal` + `diloco`)

For large models (such as [`examples/files/stories/`](../examples/files/stories/) or BPE transformers), replace the inner `sel.Program` evaluation in `fitness(...)` with a subprocess call to [`sel2metal`](https://github.com/tjamescouch/sel2metal):

```sh
# Evaluate a single mutant natively on Apple Metal or NVIDIA CUDA
sel2metal run candidate.sel fit val_loss --data dataset.npz --backend metal-f32 --out witness.npz
```

When an individual's strategy uses composable DiLoCo (`LANGUAGE = 2`),

```sel
fit via adam(0.0006, 5000) >> diloco(0.7, 0.9, 100) workers 3 batch 64 warmup 250 decay cosine
```

each candidate genome can train across heterogeneous backends (`--backend metal-f32`, `--backend cuda-tc`, `--backend cpu`) through `--diloco-dir <dir> --worker <id>/<K>`, while `drop_stage` in `SelMutator` automatically tests whether `>> diloco(...)` earns its place against single-worker `via adam(...)`.

---

## 4. From Supernet Pruning to Open-Ended Genetic Programming

Out of the box, five of `SelMutator`'s six operators (`drop_term`, `drop_stage`, `unrepeat`, `bypass`, `drop_constraint`) are **subtractive**—they prune a rich super-program downward—while `perturb` moves scalar literals bidirectionally. That makes `SelMutator` immediately suited to:

1. **Supernet & ablation GAs:** start from an expressive `.sel` model and evolve minimal high-performing sub-circuits (leave-one-out `m.singles()`, nested `m.ladder()`, or Pareto MDL search).
2. **Hyperparameter & schedule evolution:** combine `kinds=("perturb", "drop_stage")` on `via` lines and regularizer weights.

To grow *new* circuits upward from a minimal seed (open-ended Genetic Programming over `sel.nodes`), layer three constructive AST operators onto the same `_set_at` / `to_ascii` machinery in [`src/sel/mutator.py`](../src/sel/mutator.py):

- **`swap_op`:** exchange arity-compatible primitives in `N.Call` / `N.BinOp` (`relu <-> gelu <-> silu <-> tanh`, `adam <-> sgd`, `+ <-> -`).
- **`grow_stage` & `repeat_stage`:** compose shape-preserving `fn -> fn` definitions in scope onto `N.BinOp(">>", f, g)` pipelines, or step `N.BinOp("**", block, N.Num(n))` to `n + 1`.
- **Subtree crossover (`crossover(stmts_a, stmts_b)`):** swap type-compatible right-hand sides or `>>` stages directly between two diverged ASTs (`sel.parse(a)` and `sel.parse(b)`), re-render with `sel.to_ascii(...)`, and gate children with `SelMutator.loads(...)` or `SelMutator.compiles(...)`.
