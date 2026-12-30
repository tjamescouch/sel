# sel: Selection Calculus

A small language in which optimisation and machine-learning programs are written the way they are written on paper. A program states **what** is chosen, an optional `via` line states **how** it is solved, and every answer returns as a **witness** reporting how it was found and how far to trust it.

```math
\hat w \;=\; \arg\min_{w}\ \lVert y - Xw\rVert^2
```

```
fit = @ ||y - X ?w||^2            -- choose w to minimise the residual
fit via lbfgs                     -- optional: how to solve it
```

Every solve returns evidence rather than a bare number — flagging multi-start disagreement or non-smoothness automatically:

```math
\hat\mu \;=\; \arg\min_{\mu}\ \sum_i \min_c\ \lVert x_i - \mu_c\rVert^2
```

```
km = @[mu: [k, 2]] +[i] _[c] ||x[i] - mu[c]||^2       -- k-means
km via lbfgs seeds 0..9
```
```
argmin km: objective 12.5351 via lbfgs
  converged in 9 iterations, gradient norm 1.46e-08
  10 starts: objectives 12.5351 .. 487.563 (DISAGREE)
  note: local search; the objective is not smooth (min[...]), so the gradient
        test of convergence is unreliable -- check the solution directly
```

See the **[Language Tour](docs/tour.md)** for one-line softmax attention, bilevel hyperparameter tuning, DPO, variational PDEs, and the 10-line Tiny Shakespeare training program.

<p align="center">
  <a href="https://github.com/tjamescouch/sel/releases/latest/download/sel-cheat-sheet.pdf"><img src="CHEATSHEET.png" width="860" alt="The SEL cheat sheet: selections, binders, calculus, probability, tensors and recurrences beside their mathematics, the solvers, and lines easy to misread"></a>
</p>

**[The cheat sheet](CHEATSHEET.md)** places every SEL form beside its mathematical meaning (verified against the runtime in CI; [one-page PDF](https://github.com/tjamescouch/sel/releases/latest/download/sel-cheat-sheet.pdf)).

## Quickstart

```sh
pip install selection-calculus
```

From a checkout (Python 3.10+, JAX):

```sh
pip install -e ".[test]"
pytest -m "not network"
python examples/files/hello/run.py
sel compile examples/files/hello/shakespeare.sel -o hello.py
```

From Python:

```python
from sel import Program

p = Program("fit = @ ||y - X ?w||^2", data={"X": X, "y": y})
w = p.run("fit")          # a Witness: values, objective, method, convergence evidence
w["w"]                    # the solution
p.eval("X w")             # solved names remain in scope
```

```math
\mathrm{fit}=\arg\min_{w}\ \|y-Xw\|^2
```

## Examples & Benchmark

70+ self-contained programs across physics, imaging, geometry, finance, control, and machine learning — each checked against an independent numerical reference (`numpy.linalg.lstsq`, closed forms, SciPy, RK45, finite differences). Browse the **[example gallery](examples/README.md)** or scrub solved tensors live in the **[interactive viewer](https://tjamescouch.github.io/sellab/examples/viewer/)**.

<p align="center">
  <a href="examples/README.md"><img src="examples/files/vortex/vortex.png" width="830" alt="3D Navier-Stokes Burgers-Rott vortex: inward spiral and axial stretching, with the swirl profile matching the exact solution"></a>
</p>

<table align="center">
  <tr>
    <td align="center"><a href="examples/files/maxwell/README.md"><img src="examples/files/maxwell/maxwell.png" width="410" alt="Maxwell in tensor form: the light cone found, not imposed"></a></td>
    <td align="center"><a href="examples/files/swarm/README.md"><img src="examples/files/swarm/swarm.png" width="410" alt="The swarm crossing: 15,732 pairwise constraints, exactly active through the crossing"></a></td>
  </tr>
  <tr>
    <td align="center" colspan="2"><a href="examples/files/turing/README.md"><img src="examples/files/turing/turing.png" width="700" alt="Gray-Scott Turing patterns grown as one sel scan, and the feed and kill rates recovered from the pattern by the inverse fit"></a></td>
  </tr>
</table>

| Flagship | What it shows |
| --- | --- |
| [`hello`](examples/files/hello/README.md) | Complete Tiny Shakespeare training program (bigram & MLP) in 10 lines — start here |
| [`soapfilm`](examples/files/soapfilm/README.md) | Minimal-surface nonlinear PDE in 3 lines, cross-checked against a finite-difference solve |
| [`choreo`](examples/files/choreo/README.md) | Three-body figure-eight found as an action minimum over Fourier coefficients (`2e-6` drift under Newton integration) |
| [`stories`](examples/files/stories/README.md) | 1.4M-parameter causal transformer trained as one argmin, matching an independent NumPy pass to `1e-12` |
| [`vortex`](examples/files/vortex/README.md) | 3D Navier–Stokes Burgers–Rott vortex family matching exact closed-form circulation to `2e-13` |
| [`ct`](examples/files/ct/README.md) | Radon transform, filtered backprojection, and nonnegative-TV tomographic reconstruction in one file |

How fast is it? **SEL costs about 1.8 s to start a program, then 1.3x hand-written JAX on heavy work; on small problems a purpose-built solver is a median 79x faster.** Details and methodology live in **[the benchmark](examples/files/benchmark/README.md)**.

## One `.sel` File, Every Target

Full details live in **[Compilation Targets](docs/compilers.md)**:

| Target | Compiler / Bridge | Summary |
| --- | --- | --- |
| **Standalone JAX & StableHLO** | `sel compile` | Emits a dependency-free JAX Python file matching the interpreter bit-for-bit (stochastic runs included) and exporting via `jax.export`. |
| **Apple Metal, NVIDIA CUDA, WebGPU & WASM** | [`sel2metal`](https://github.com/tjamescouch/sel2metal) | Closed C++20 compiler & runtime emitting `.metal` (`f32`/`df64`), `.cu` (`f64`/`df64`/`f32`/`cuda-tc`), WebGPU `.wgsl` (`--target wgsl --plan`, `webgpu-f32`), Linux `OpenBLAS` (`PORTABLE=1`), and in-browser WebAssembly (`WASM=1`) with zero Python or JAX. |
| **WebGL2 / GLSL & Zero-Backend Browser Apps** | [`sel2metal`](https://github.com/tjamescouch/sel2metal) | Symbolic SEL Jacobians, PDEs, and solvers lowered into live WebGL2/GLSL & WebGPU instruments: [`ospice`](https://github.com/tjamescouch/ospice), [`owavefront`](https://github.com/tjamescouch/owavefront), [`owaveform`](https://github.com/tjamescouch/owaveform), and [`hair-trigger`](https://github.com/tjamescouch/hair-trigger). |
| **Fixed-Point Verilog RTL** | [`sel2rtl`](https://github.com/tjamescouch/sel2rtl) | Lowers recurrences, constrained controllers, on-chip learners, and attention maps to synthesizable Verilog, verified in Icarus, [`owaveform`](https://github.com/tjamescouch/owaveform), `yosys`, and `z3`. |
| **Hugging Face `safetensors` → `.sel`** | [`hf2sel`](https://github.com/tjamescouch/hf2sel) | Lowers pre-trained Hugging Face LLMs & multimodal VLMs AST-to-AST into compact `.sel` + `tensors.npz` programs for GPU/WebGPU/CPU execution. |

## Documentation

| Guide | Description |
| --- | --- |
| **[docs/tour.md](docs/tour.md)** | One-line mathematical tour, `shakespeare.sel` walkthrough, and Python `Program` API |
| **[CHEATSHEET.md](CHEATSHEET.md)** | One-page generated table of SEL forms beside their mathematical notation |
| **[GUIDE.md](GUIDE.md)** | Complete language reference, `via` solver strategies, cookbook, and common pitfalls |
| **[docs/compilers.md](docs/compilers.md)** | Standalone JAX/StableHLO, `sel2metal` Metal/CUDA/WebGPU/WASM/WebGL2 targets, `sel2rtl` Verilog synthesis, and `hf2sel` model ingest |
| **[docs/guarantees.md](docs/guarantees.md)** | Parser round-trip fuzzing, witness certification, bounded memory, and frozen [`LANGUAGE.json`](LANGUAGE.json) |
| **[conformance/](conformance/README.md) & [adversarial/](adversarial/README.md)** | 110 shared language-conformance cases and 34 solver stress traps |
| **[NOTES.md](NOTES.md) & [CHANGELOG.md](CHANGELOG.md)** | Design notes, runtime internals, and release history since 1.0 |
| **[owl/product.md](owl/product.md)** | Product specification, component contracts, and behavior specs (part of [omnicompile](https://github.com/tjamescouch/omnicompile)) |

## License

[MIT](LICENSE).
