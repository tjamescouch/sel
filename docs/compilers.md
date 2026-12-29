# Compilation Targets

A `.sel` file is pure mathematical specification, free of hardware or framework annotations. Independent compilers and bridges lower the same `.sel` source files to standalone JAX/StableHLO, Apple Metal, NVIDIA CUDA, WebGPU (`WGSL`), in-browser WebAssembly & WebGL2/GLSL shaders, Linux C++/OpenBLAS, and fixed-point Verilog RTL — and ingest pre-trained Hugging Face models directly into `.sel`.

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

## 3. Native Metal, CUDA, WebGPU, WebAssembly & Browser Shaders ([`sel2metal`](https://github.com/tjamescouch/sel2metal))

[`sel2metal`](https://github.com/tjamescouch/sel2metal) is a closed C++20 / Objective-C++ compiler and GPU/CPU/Web runtime with zero Python or JAX dependencies:

- **Direct GPU execution & standalone shader emission:** `sel2metal run file.sel` compiles, solves, and prints certified witnesses; `sel2metal emit --target metal|cuda|wgsl` writes standalone Metal Shading Language (`.metal`), CUDA C++ (`.cu`), and WebGPU (`.wgsl` + `--plan plan.json`) compute kernels.
- **Precision-polymorphic GPU arithmetic (`f32`, `df64`, `f64`, `cuda-tc`):** Emits native `float` (`metal-f32`, `webgpu-f32`) and Knuth/FMA double-float (`metal-df64`) on Apple Silicon, and `cuda-f64`, `cuda-df64`, `cuda-f32`, and Tensor Core `cuda-tc` via NVRTC and the CUDA Driver API on NVIDIA GPUs, plus portable float64 Linux/OpenBLAS builds (`make PORTABLE=1`).
- **WebGPU, WebAssembly & WebGL2/GLSL in the browser:** `make WASM=1 web` compiles the compiler and float64 reference to an in-page ES module (`sel2metal.mjs`) that runs `.sel` witnesses or emits WGSL + dispatch plans live in the tab; `make WEBGPU=1` validates `webgpu-f32` against Dawn and `naga` across 97/98 gallery programs. Symbolic SEL Jacobians, PDE fluxes, and solvers also lower directly into WebGL2/GLSL and WebGPU browser instruments ([`ospice`](https://github.com/tjamescouch/ospice), [`owavefront`](https://github.com/tjamescouch/owavefront), [`owaveform`](https://github.com/tjamescouch/owaveform), and [`hair-trigger`](https://github.com/tjamescouch/hair-trigger)).
- **Live cross-checking:** `sel2metal` imports and runs this repository's gallery examples, benchmark cases, [`conformance/suite.json`](../conformance/README.md), and [`adversarial/suite.json`](../adversarial/README.md) directly against `sel`'s published answers across native, portable, WebGPU, and WASM builds.

---

## 4. Hugging Face `safetensors` → `.sel` ([`hf2sel`](https://github.com/tjamescouch/hf2sel))

[`hf2sel`](https://github.com/tjamescouch/hf2sel) ingests standard Hugging Face `safetensors` LLM and multimodal VLM repositories (GPT-2, Llama/SmolLM2, Qwen2.5, ViT, SigLIP/SmolVLM) AST-to-AST into compact ~30–55 line `.sel` programs + `tensors.npz` archives ready for differentiable execution on `sel2metal`, WebGPU, or CPU with zero PyTorch runtime.
