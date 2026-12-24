# Compilation Targets

A `.sel` file is pure mathematical specification, free of hardware or framework annotations. Three independent compilers lower the same `.sel` source files to standalone JAX/StableHLO, fixed-point Verilog RTL, and native GPU compute shaders.

---

## 1. Standalone JAX & StableHLO (`sel compile`)

```sh
sel compile examples/files/hello/shakespeare.sel -o hello.py     # runs without SEL installed
```

`sel compile` emits a single readable Python module — a prelude of plain JAX helpers followed by `program(**data)` exposing `fit_objective`, `fit_init`, and `fit_solve` for each selection (with iterated selections lowered to a single `lax.scan`).

- **Exact interpreter parity:** Parameter initialisation, minibatch draws, and reparameterised noise derive from identical keys, so compiled runs reproduce interpreted runs even under stochastic training (`hello` matches to `~1e-15`; `grpo`'s 41 iterates match to `1e-12`).
- **StableHLO export:** Compiled programs export cleanly through `jax.export` to StableHLO.
- **Broad solver lowering:**
  - Smooth nested (bilevel) selections lower the inner argmin to a Newton solve differentiable via the implicit function theorem.
  - Function unknowns of any arity lower to Clenshaw evaluation over Chebyshev coefficient tensors.
  - Min-max games lower to descent–ascent inside a single `lax.scan`.
  - Equality constraints lower to KKT solves, box bounds to L-BFGS-B, general inequalities to augmented Lagrangian solves, and coupled recurrences to a single `lax.scan`.
  - Any remaining unsupported construct lowers to an explicit named stub explaining why (or fails at compile time under `--strict`).

---

## 2. Fixed-Point Verilog RTL ([`sel2rtl`](https://github.com/tjamescouch/sel2rtl))

A SEL recurrence is already a synchronous register update. [`sel2rtl`](https://github.com/tjamescouch/sel2rtl) reads the `.sel` syntax tree directly (plus a JSON sidecar for Q-format bit widths, stream shapes, and resource schedules) and emits synthesizable fixed-point Verilog with no per-model handwritten HDL.

- **Post-training hardware:** Solve a selection in `sel` and bake the witness values (LQR gains, FIR taps, identified state-space matrices, lookup tables, or transformer weights) into hardware constants and delay lines.
- **Pre-training (on-chip learning & constrained control):** `sel2rtl` symbolically differentiates the program's `@[...] E (...)` objective on the SEL AST to derive hardware parameter updates — gradient steps (`via sgd`), box-projected steps (`via pgd`), dual ascent under affine constraints (`via dual_ascent`), or exact closed forms — keeping weights live in registers or block RAM.
- **Datapath & scheduling coverage:** Lowers recurrences, vectors, matrices, causal/multi-head/routed attention maps, table reads, and `relu`, `sqrt`, `exp`, division, and `norm`. Sidecar schedules time-multiplex large graphs onto a small pool of shared hardware multipliers; unsupported constructs are refused by name.
- **Multi-referee verification:** Every build is checked bit-for-bit against an exact integer reference in [Icarus Verilog](https://steveicarus.github.io/iverilog/) and [`owaveform`](https://github.com/tjamescouch/owaveform), checked against `sel`'s float64 answer, and — where a range contract is stated — proved overflow-free across all in-range input streams by `z3` induction (plus `yosys` + `z3` RTL-to-DAG equivalence). Coverage across this repository's examples is [generated automatically](https://github.com/tjamescouch/sel2rtl/blob/main/docs/slice_survey.md).

---

## 3. Native Apple Metal & NVIDIA CUDA ([`sel2metal`](https://github.com/tjamescouch/sel2metal))

[`sel2metal`](https://github.com/tjamescouch/sel2metal) is a closed C++20 / Objective-C++ compiler and GPU runtime with zero Python or JAX dependencies:

- **Direct GPU execution & standalone shader emission:** `sel2metal run file.sel` compiles, solves, and prints certified witnesses on the GPU; `sel2metal emit` and `sel2metal cuda` write standalone Metal Shading Language (`.metal`) and CUDA C++ (`.cu`) compute kernels.
- **Precision-polymorphic arithmetic (`f32`, `df64`, `f64`):** Because Apple Silicon GPUs lack hardware `float64` ALUs, `sel2metal` emits both native `float` (`metal-f32`) kernels for high-throughput first-order training and Knuth/FMA double-float (`metal-df64`) kernels so second-order (`lbfgs`, `newton`) and constrained solvers converge well past single precision. On NVIDIA GPUs (`make CUDA=1`), it compiles and executes native `cuda-f64`, `cuda-df64`, and `cuda-f32` kernels via NVRTC and the CUDA Driver API.
- **Live cross-checking:** `sel2metal` imports and runs this repository's gallery examples, benchmark cases, [`conformance/suite.json`](../conformance/README.md), and [`adversarial/suite.json`](../adversarial/README.md) directly against `sel`'s published answers. It maintains its own `README.md`, `THESIS.md`, and verification suite independently of this repository's CI.
