# sel: Selection Calculus

A small language in which optimisation and machine-learning programs are
written the way they are written on paper. A program states **what** is
chosen; a separate `via` line states **how** it is solved; and every answer
comes back as a **witness** that says how it was found and how far to trust
it. Runs on JAX; compiles to standalone JAX. Python 3.10+. Separate
compilers take the same files to [Verilog](#compiles-to-verilog) and to
[Metal](#compiles-to-metal).

```math
\hat w \;=\; \arg\min_{w}\ \lVert y - Xw\rVert^2
```

```
fit = @ ||y - X ?w||^2            -- least squares: choose w to minimise the residual
fit via lbfgs                     -- optional: how to solve it
```

The answer is not a number — it is evidence:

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
  mu = [[-0.0534811, 3.99551], [3.84876, -0.0678297], [-0.00732273, -0.0487387]]
  note: local search; the objective is not smooth (min[...]), so the gradient
        test of convergence is unreliable -- check the solution directly
```

## One line each

```math
\min_{\lambda \ge 0}\ \lVert y_v - X_v\,\hat w(\lambda)\rVert^2
\qquad\text{where}\qquad
\hat w(\lambda) = \arg\min_w\ \lVert y - Xw\rVert^2 + \lambda\lVert w\rVert^2
```

```
tune = @[l >= 0] ||yv - Xv R(l)||^2                          -- a hyperparameter, tuned by
                                                             -- differentiating THROUGH the
                                                             -- inner ridge solve R(l)
```

```math
\mathrm{attn}(Q, K, V)_i \;=\; \sum_j \frac{e^{Q_i \cdot K_j/\sqrt d}}{\sum_{j'} e^{Q_i \cdot K_{j'}/\sqrt d}}\, V_j
```

```
attn(Q, K, V)[i] = E[j ~ %[j; sqrt(d)] -Q[i] . K[j]] V[j]    -- softmax attention, exactly
```

```math
\max_{W}\ \mathbb{E}_{(c,\,w,\,l) \sim P}\ \log\sigma\!\Big(\beta\,\big(\Delta_W(c, w) - \Delta_W(c, l)\big)\Big),
\qquad \Delta_W(c, y) = \log\tfrac{\pi_W(y\mid c)}{\pi_{\mathrm{ref}}(y\mid c)}
```

```
dpo = @+[W: [C, K]] E[(c, w, l) ~ P]                         -- DPO; IPO, SimPO and ORPO are
        lsig(b (dlp(W, c, w) - dlp(W, c, l)))                -- one-line edits of this line
```

```math
\min_{u}\ \int_0^1\!\!\int_0^1 \sqrt{1 + u_x^2 + u_y^2}\;dx\,dy
```

```
area = @[v: (R, R) -> R] int[x: 0..1, y: 0..1]               -- a soap film: the minimal-
         sqrt(1 + dx(u)(x, y)^2 + dy(u)(x, y)^2)             -- surface PDE as an argmin
```

Each of these runs, in [`examples/`](examples/README.md), checked against an
independent reference — `numpy.linalg.lstsq`, closed forms, scipy, RK45,
finite differences — because a language whose programs *are* the math should
be held to the math.

**[The cheat sheet](CHEATSHEET.md)** puts SEL beside the mathematics it means, one
line each. It is generated, and every line is run against its mathematics by
the tests; a [one-page PDF](https://github.com/tjamescouch/sel/releases/latest/download/sel-cheat-sheet.pdf)
comes with each release.

<p align="center">
  <a href="https://github.com/tjamescouch/sel/releases/latest/download/sel-cheat-sheet.pdf"><img src="CHEATSHEET.png" width="860" alt="The SEL cheat sheet: selections, binders, calculus, probability, tensors and recurrences beside their mathematics, the solvers, and lines easy to misread"></a>
</p>

## Quickstart

```
pip install selection-calculus      # from PyPI -- import sel
```

or, for the tests and examples, from a checkout:

```
pip install -e ".[test]"            # jax, numpy, scipy; pytest, pandas, pillow for the tests
pytest -m "not network"             # offline suite, a few minutes on a laptop CPU
python examples/files/hello/run.py        # hello world: a bigram model of Shakespeare, plus a sample
```

The hello world, `examples/files/hello/shakespeare.sel`, is a complete training
program — data, model, objective, solver, held-out evaluation:

```math
\hat W = \arg\min_{W}\ \mathbb{E}_{(x,\,y) \sim D_{\mathrm{tr}}}\ \mathrm{xent}\big(\mathrm{bigram}_W(x),\, y\big),
\qquad \mathrm{loss} = \mathbb{E}_{(x,\,y) \sim D_{\mathrm{te}}}\ \mathrm{xent}\big(\mathrm{bigram}_{\hat W}(x),\, y\big)
```

```
C     = corpus("tinyshakespeare")         -- 1.1M characters, 65 distinct
V     = vocab(C)
D     = windows(C, 1)                      -- (x, y): each character and the one after it
Dtr   = train(D, 0.9)
Dte   = test(D, 0.9)

bigram(v) ? Wt[v, v] = \c. Wt[c]          -- logits for the next character, given this one
model = bigram(V)

fit   = @ E[(x, y) ~ Dtr] xent(model x, y)
fit   via adam(0.05, 3000) batch 1024

loss  = E[(x, y) ~ Dte] xent(model x, y)  -- held-out cross-entropy, nats per character
```

It reaches 2.464 nats/char in about 6 s (a count-based bigram on the same
split: 2.455); `--mlp` runs an 8-character MLP that reaches 1.797.

From Python:

```python
from sel import Program
p = Program("fit = @ ||y - X ?w||^2", data={"X": X, "y": y})
w = p.run("fit")          # a Witness: values, objective, method, convergence evidence
w["w"]                    # the solution
p.eval("X w")             # solved names are readable in the program's scope
```

## The examples

Every flagship is self-contained and carries a differential test — the check
is part of the example. Each one draws its own picture from the solved
program: see the **[example gallery](examples/README.md)** — or open the
**[interactive gallery](https://tjamescouch.github.io/sellab/examples/viewer/)**, where every example's solved tensors
draw live in the browser: curves on their real axes, images with
window/level, volumes you can scrub cut by cut.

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

| | What it shows |
| --- | --- |
| [`examples/files/hello/`](examples/files/hello/README.md) | A complete training program in 10 lines: Tiny Shakespeare, a bigram and an MLP — start here |
| [`examples/files/soapfilm/`](examples/files/soapfilm/README.md) | A nonlinear PDE in three lines: the minimal surface over a wavy wire frame, cross-checked against a finite-difference solve |
| [`examples/files/choreo/`](examples/files/choreo/README.md) | The three-body figure-eight as a strict local minimum of the action over a curve's Fourier coefficients, found from a Lissajous seed, the bodies staying on it under a sel-free Newton integration to 2e-6 |
| [`examples/files/stories/`](examples/files/stories/README.md) | A transformer learns English over lunch: 1.4M parameters on TinyStories, trained as one argmin; the solved model equals an independent numpy forward pass to 1e-12 |
| [`examples/files/vortex/`](examples/files/vortex/README.md) | The 3D Navier–Stokes Burgers–Rott vortex family at three viscosities, each circulation profile matching the exact closed form (to 2e-13) |
| [`examples/files/ct/`](examples/files/ct/README.md) | Computed tomography in one file: the Radon transform, filtered backprojection, and the nonnegative-TV argmin that replaces it and halves its RMSE — all matching NumPy/SciPy to ~1e-12 |

…and 65 more — physics, imaging, geometry, finance, learning, control, solvers — in the
**[example gallery](examples/README.md)**, each with its picture and the
independent check it carries.

How fast is it? **SEL costs about 1.8 s to start a program, then 1.3x hand-written JAX on heavy work; on small problems a purpose-built solver is a median 96x faster.**
**[The benchmark](examples/files/benchmark/README.md)**
times each example's SEL solve against its own reference on the same
machine, and says which comparisons are fair and why the rest are not.

## Compiles to standalone JAX

```
sel compile examples/files/hello/shakespeare.sel -o hello.py     # runs without SEL
```

The output is one readable Python file — a prelude of plain JAX helpers,
then `program(**data)` with `fit_objective`, `fit_init`, `fit_solve` per
selection; an iterated selection becomes a single `lax.scan`. Compiled code
reproduces the interpreter **exactly** — parameter initialisation,
minibatch draws and reparameterised noise are derived identically, so even
stochastic training runs match (hello world to ~1e-15, GRPO's 41 iterates
to 1e-12) — and exports through `jax.export` to StableHLO. Smooth nested
selections compile too — the inner argmin becomes a Newton solve that is
differentiable by the implicit function theorem — as do function unknowns
of any arity (Clenshaw evaluation of the coefficient tensor), min-max games
(descent–ascent as one `lax.scan`), equality constraints (KKT), simple
bounds (L-BFGS-B), general inequality constraints (augmented Lagrangian),
and coupled recurrences (one `lax.scan`). The few remaining gaps become
stubs that say why (or errors with `--strict`).

## Compiles to Verilog

A SEL recurrence is already a register update, and
[sel2rtl](https://github.com/tjamescouch/sel2rtl) compiles it to
fixed-point Verilog by reading the `.sel` file's own syntax tree — no
per-model code. Two modes: **post-training**, where a selection is solved
in SEL and the witness's values (gains, filter taps, identified state-space
matrices, a trained table) are baked into the datapath as constants; and
**pre-training**, where the chip keeps learning: sel2rtl derives the update
from the program's own `@[...] E (...)` objective (a gradient step, a
projected step under box constraints, dual ascent under affine ones, or a
closed form where one exists), so the weights are registers or a block RAM.
Recurrences, vectors and matrices, attention maps, table reads and
`relu`, `sqrt`, `exp`, division and `norm` all lower; a schedule in a
sidecar file runs the same program on a few shared multipliers; what
cannot be compiled is refused by name.
Every build is held to an exact integer reference bit-for-bit in
[Icarus](https://steveicarus.github.io/iverilog/) and
[owaveform](https://github.com/tjamescouch/owaveform), **and to SEL's
own float answer** — and where a no-overflow
contract can be proved, z3 proves it by induction for every in-range
input stream. The honest coverage map of this repo's own examples is
[generated, not claimed](https://github.com/tjamescouch/sel2rtl/blob/main/docs/slice_survey.md).

## Compiles to Metal

[sel2metal](https://github.com/tjamescouch/sel2metal) is a separate
compiler and runtime for Apple Silicon, written in C++ and Objective-C++.
It reads the same `.sel` files, emits standalone Metal Shading Language
(`.metal`) compute shaders, and solves selections on the GPU with no
Python and no JAX: `sel2metal run file.sel` solves and prints witnesses,
`sel2metal emit` writes the shader. Apple GPUs have no 64-bit floats, so
it emits either plain `float` shaders for first-order training or
double-float (`df64`) shaders so that `lbfgs`, `newton` and constrained
solves can converge past float32. Its examples page runs this repo's
gallery and benchmark cases, read live from a checkout of this repo, side
by side with the results published here. It has its own README, its own
`THESIS.md` and its own checks; nothing in this repo tests it.

## What is guaranteed

* Programs round-trip: `parse(print(t)) == t`, fuzz-tested on 10,000 random
  trees per run, and the ASCII form is canonical.
* Every runtime claim is a test against an independent reference
  (`numpy.linalg.lstsq`, closed forms, RK45, scipy, count models).
* Compiled and interpreted runs match to machine precision, stochastic
  training included.
* A float32 run says so on its witness and skips the curvature check; `certify: f64`
  re-judges the float32 answer once in float64 without moving it.
* Memory is bounded: large expectations evaluate in chunks with activations
  recomputed in the backward pass (`SEL_CHUNK` sets the chunk size;
  `SEL_F32=1` switches to single precision).
* The language is frozen. Its keywords, operators, builtins, prelude, solvers
  and `via` options are listed in [LANGUAGE.json](LANGUAGE.json), read out of
  the implementation, and a test fails when the two differ. sel is implemented
  three times (here, [sel2rtl](https://github.com/tjamescouch/sel2rtl) and
  [sel2metal](https://github.com/tjamescouch/sel2metal)), so an addition is
  three additions; `tools/language_surface.py` says how one is made.
* The three implementations are held to one file. [conformance/](conformance/README.md)
  is 105 small programs with what must be true of each (a value within a
  tolerance, a verdict, a refusal, a syntax error), most of them stated from a
  closed form. sel runs them on every pull request, and sel2metal and sel2rtl
  run the same `suite.json`.

## Going deeper

* 34 programs written to break a solver, each with what must be true of it, and sel and
  sel2metal side by side on them: [adversarial/](adversarial/README.md).
* [GUIDE.md](GUIDE.md) — the language reference: every construct, the
  strategy options, the cookbook, and the rules that catch people.
* [NOTES.md](NOTES.md) — design notes and release history: what runs and how
  it is checked, how the runtime works, the front end and REPL, repository
  layout, and the rules the implementation settled.
* [CHANGELOG.md](CHANGELOG.md) — what changed in each release since 1.0.
