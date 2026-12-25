# Documentation

Focused guides extracted from the top-level [`README.md`](../README.md), alongside the full language reference and cross-compiler test suites.

| Document | Contents |
| --- | --- |
| **[Language Tour & Hello World](tour.md)** | Side-by-side mathematics and SEL (`least squares`, `k-means` witnesses, bilevel tuning, softmax attention, DPO, minimal-surface PDEs), the complete `shakespeare.sel` training program, and the Python `Program` API. |
| **[Compilation Targets](compilers.md)** | How one `.sel` file compiles to standalone JAX / StableHLO (`sel compile`), fixed-point Verilog RTL ([`sel2rtl`](https://github.com/tjamescouch/sel2rtl)), and standalone Apple Metal / NVIDIA CUDA shaders ([`sel2metal`](https://github.com/tjamescouch/sel2metal)). |
| **[Guarantees & Verification](guarantees.md)** | Parser round-trip fuzzing, witness certification (`float64` and `certify: f64`), bounded-memory chunking, frozen [`LANGUAGE.json`](../LANGUAGE.json), and cross-compiler conformance. |
| **[Genetic Algorithms & Program Search](genetic-algorithms.md)** | Evolving `.sel` syntax trees with `sel.SelMutator`: bitmask/subset genomes, uniform AST-site crossover, Minimal Description Length (MDL) fitness, GPU/DiLoCo evaluation, and constructive GP extensions. |
| **[Cheat Sheet](../CHEATSHEET.md)** | Generated one-line correspondence between SEL and standard mathematical notation ([PDF](https://github.com/tjamescouch/sel/releases/latest/download/sel-cheat-sheet.pdf)). |
| **[Language Guide](../GUIDE.md)** | Complete reference: every construct, `via` solver option, cookbook recipe, and common pitfalls. |
| **[Example Gallery](../examples/README.md)** | 70+ self-contained programs across physics, imaging, geometry, finance, control, and ML — plus the [interactive browser viewer](https://tjamescouch.github.io/sellab/examples/viewer/) and [benchmark](../examples/files/benchmark/README.md). |
| **[Conformance](../conformance/README.md) & [Adversarial](../adversarial/README.md)** | 107 language-conformance cases and 34 solver stress traps shared across `sel`, `sel2rtl`, and `sel2metal`. |
| **[Design Notes](../NOTES.md) & [Changelog](../CHANGELOG.md)** | Runtime architecture, solver design decisions, and release history since 1.0. |
