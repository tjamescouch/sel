# sel: Selection Calculus Language

A front end (lexer, Pratt parser, printer), a runtime and a compiler to JAX for
the Selection Calculus language. Python 3.10+.

## Quickstart

The full language reference is [GUIDE.md](GUIDE.md).

```
pip install -e ".[test]"            # jax, numpy, scipy; pytest, pandas, pillow for the tests
pytest -m "not network"             # offline suite, about 2 minutes on a laptop CPU
pytest                              # adds one test that downloads Tiny Shakespeare (1.1 MB)
python examples/hello/run.py        # hello world: a bigram model of Shakespeare, plus a sample
```

The hello world, `examples/hello/shakespeare.sel`:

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

`corpus(name)` downloads a standard corpus once, checks its SHA-256 and caches
it in `$SEL_CACHE` (default `~/.cache/sel`). Offline, save the file there
yourself. Expected results on one CPU, seed 0:

| Program | Held-out loss (nats/char) | Bits/char | Time |
| --- | --- | --- | --- |
| uniform over 65 characters | 4.174 | 6.02 | |
| `shakespeare.sel` (bigram) | 2.464 | 3.55 | about 6 s |
| count-based bigram, same split (reference) | 2.455 | 3.54 | |
| `shakespeare_mlp.sel` (8 characters, embedding + MLP) | 1.797 | 2.59 | about 20 s |

`python examples/hello/run.py --mlp` runs the second. Both compile:
`sel compile examples/hello/shakespeare.sel -o hello.py` gives the same
numbers to about 1e-15.

For a bigger showcase, `examples/transformer/` is a causal transformer LM in
30 lines, on a corpus built so the held-out loss *proves* attention reaches
back and the causal mask does not leak (`python examples/transformer/run.py`).

From Python, `p = sel.load(path)`; `p.run("fit")` trains; `p.eval("loss")`
evaluates; `p["C"]` is any definition; `p.fn("model")` is a trained function
as a Python callable (`run.py` samples text with it).

## Compiling to JAX

```
python -m sel compile examples/learning.sel -o learning.py         # standalone JAX
python -m sel compile examples/programs.sel -o programs.py --data examples/data.npz
python learning.py                                                  # runs without SEL
```

The output is one readable Python file: a prelude of plain JAX helpers, then
`program(**data)`, which returns every definition as a JAX function. A
selection `fit` becomes `fit_objective(params)`, `fit_init()` and
`fit_solve()`; an iterated selection becomes a single `lax.scan`. Generated
code needs only `jax`, `numpy` (and `scipy` for L-BFGS, `PIL` for images), so
it can be read, edited, dropped into an existing training stack, or exported:
compiled functions go through `jax.export` to StableHLO unchanged.

For example, GRPO's surrogate (`examples/grpo/grpo_compiled.py`):

```python
def surrogate(W, Wo, c, cx=CX):
    s = draw(pi(Wo, c), G, cx)
    R = grid((lambda g: r[c, s[g]]), [(0, s.shape[0])])
    A = grid((lambda g: (R[g] - jnp.mean(R)) / (jnp.std(R) + 1e-6)), [(0, R.shape[0])])
    rho = grid((lambda g: jnp.exp(logp(W, c, s[g]) - logp(Wo, c, s[g]))), [(0, s.shape[0])])
    return reduce_over(jnp.sum, (lambda g: jnp.minimum(ap(rho[g], A[g]), ...)) / G), ...)
```

**Specialisation.** The compiler asks the interpreter, once, for what the
source leaves implicit (the shape of `?w`, strategy arguments), so output is
specialised to the example data's shapes, as `jax.jit` specialises to its
arguments.

**Correctness.** `tests/test_compile.py` runs compiled code against the
interpreter: least squares, MPC, likelihood fitting and attention match to
1e-8 or better; GRPO's 41 iterates match to 1e-12 (randomness is derived
identically); networks reach the same optimum from a different random start.

**Speed.** GRPO (40 iterations): interpreter 11.7 s, compiled 4.0 s including
compilation, 1.6 s per further run (e.g. a new seed).

**Not compiled yet** (these become stubs that raise `NotImplementedError`, or
an error with `--strict`): selections with constraints, nested selections,
min-max games, function variables (`u: R -> R`), and Python functions passed
as data.

## Running programs

```
python examples/make_data.py                                      # writes examples/data.npz
python examples/run_examples.py                                   # solve every example selection
python examples/run_examples.py programs.sel meta game            # or just some
python -m sel run examples/programs.sel osc --data examples/data.npz --via "lbfgs"
```

```python
from sel import Program
p = Program("fit = @ ||y - X ?w||^2", data={"X": X, "y": y})
w = p.run("fit")          # Witness: values, objective, method, convergence evidence
w["w"]                    # the solution
p.eval("X w")             # evaluate any expression in the program's scope
```

A witness reports how it was found and how far to trust it:

```
argmin km: objective 12.5351 via lbfgs
  converged in 9 iterations, gradient norm 1.46e-08
  10 starts: objectives 12.5351 .. 487.563 (DISAGREE)
  mu = [[-0.0534811, 3.99551], [3.84876, -0.0678297], [-0.00732273, -0.0487387]]
  note: local search; ...; the objective is not smooth (min[...]), so the gradient
        test of convergence is unreliable -- check the solution directly
```

### What runs (all checked against independent references in `tests/test_runtime.py`)

| Program | Check | Time |
| --- | --- | --- |
| least squares `@ \|\|y - X ?w\|\|^2` | equals `numpy.linalg.lstsq` to 1e-10 | < 2 s |
| ridge `R(l)` and validation tuning (nested selection) | closed form to 1e-10; tuning beats a 2,000-point reference grid | ~4 s |
| SVM with hinge loss | separates the data; witness flags nonsmoothness | ~2 s |
| k-means, 10 starts | recovers centres within 0.2; witness reports disagreeing starts | ~3 s |
| damped oscillator ODE with `u: R -> R`, boundary conditions | exact solution to 1e-9 (observed 2e-13) | ~6 s |
| MLP classifier from modules, `>>`, `E[(x, y) ~ D]` | 100% train accuracy; `pred[i] = net X[i]` uses trained weights | ~3 s |
| attention as `E[j ~ %[j; sqrt(d)] ...]` | equals softmax attention to 1e-12 | < 1 s |
| Einstein sums, `'[w]` gradients, `via` overrides, error messages | exact | |
| ridge tuning **by gradient** through the inner solve (implicit differentiation) | same optimum as grid search to 1e-9 | ~4 s |
| implicit MAML: 12 inner selections, vectorised, differentiated | closed-form meta-solution to 1e-10 | ~4 s |
| RNN as a recurrence `s[t] = tanh(Wh s[t-1] + Wx xs[t]), s[0] = ...` | NumPy loop to 1e-12 | < 1 s |
| MPC as a recurrence, and as "for all t" constraints `x[t+1] = A x[t] + B u[t]` | both match a least-squares reference (1e-10, 1e-6) | ~2 s each |
| projection onto row simplices `st +[j] Q[i, j] = 1` with `Q >= 0` | sorting-based projection to 1e-5 | ~2 s |
| Gaussian maximum likelihood via `log N(mu, exp(ls)) x` | sample mean and std to 1e-8 | ~1 s |
| reparameterised sampling `E[z ~ N(mu, 1)]`; `E[z ~ N]` with inferred shape | target within Monte-Carlo error; converges as 1/sqrt(S) | ~2 s |
| `U(1, 4)` (exact discrete), `KL(N(m, s), N)` | exact | |
| min-max game `@[x] ^[y] ...` by gradient descent-ascent | analytic saddle point to 1e-10 | ~1 s |
| GAN (networks for both players) | runs; value reaches -2 log 2; spread under-fit (smoke test only) | ~15 s |

### How the runtime works

* **Values.** Tensors are JAX arrays. Selections are lazy values, solved when
  their witness is needed. Modules are constructors; each call makes fresh
  parameters. Distributions are data sets (`data(X, Y)`) and soft selections.
* **Shape discovery.** `?w` starts shapeless. The objective is first evaluated
  in discovery mode; the first operation pairing w with a tensor fixes its
  shape (`X ?w` gives w the length of X's rows), like a lazily initialised layer.
* **Index ranges from usage.** In `+[i] f(x[i])` the range of i is the length of
  the axis it indexes, found with a probe; the body is then vectorised with `vmap`.
* **Strategies.** A `via` line or `run(name, via=...)` picks the solver: `newton`
  (`lsq`), `lbfgs`, `adam(lr, steps)`, `grid(values)`, `nelder`; options `disc u:
  cheb(n)`, `seeds a..b` (multi-start), `warmup W` and `decay cosine` (learning-rate
  schedules), and `measure N` (witnesses of stochastic runs measure on N sampled
  rows instead of the full data). `SEL_F32=1` in the environment switches to
  single precision. Without one, the default is Newton for
  small smooth problems, L-BFGS for networks or large problems, and grid or
  Nelder-Mead when the objective contains an inner selection.
* **Constraints** (`st ...`, `@[l >= 0]`) use an augmented Lagrangian.
* **Witnesses** carry the method, iterations, gradient norm, constraint
  violation, multi-start spread, and notes (non-smooth objective, optimum on the
  edge of a grid).

### v0.2 additions

* **Continuous distributions.** `N`, `N(mu, s)`, `U(a, b)` (integers give an
  exact discrete uniform). Draws are reparameterised (`mu + s * eps`), so
  gradients flow through samples. Noise is fixed per expectation and per data
  row (sample-average approximation), so objectives are deterministic and every
  solver applies; set the count with `Program(..., samples=S)` or `samples S`
  in a strategy. `log D x` is a stable log-density; `KL(p, q)` is closed form for
  normals. The shape of `z ~ N` is inferred from how z is used.
* **Gradients through selections.** An inner selection inside a differentiated
  objective is solved by Newton's method and differentiated with the implicit
  function theorem (`jax.lax.custom_root`), including under `vmap`. Nested
  problems now default to gradient solvers; an inner selection *with
  constraints* still needs `grid` or `nelder`.
* **Min-max games.** `@[x] ^[y] f` (or `@+[x] _[y] f`) is solved by alternating
  gradient descent-ascent: `via gda(lr, steps)` (default) or `via adam(lr, steps)`.
* **Recurrences.** `s[t] = f(s[t-1], ..., t)` plus base cases `s[0] = ...` runs as
  `lax.scan`; lags `s[t-k]` need k base cases. `where` clauses now reach inside
  selections, so a trajectory can be defined from the decision variable.
* **Offset indices and "for all" constraints.** `x[t+1]` and `s[t-1]` narrow an
  index's range; a constraint with free indices holds for every index value.
  Unequal plain ranges (`a[i] b[i]` with different lengths) are an error unless
  offsets show the overlap is intended.

### v0.3: stochastic training and data loading

**Stochastic solvers.** `sgd(lr, steps)`, `adam(lr, steps)` and `gda(lr, steps)`
draw fresh noise every step, and with the option `batch B` a fresh minibatch
of B rows from every data set. Newton, L-BFGS and grid search keep exact,
deterministic objectives. A stochastic witness reports a step budget, not
convergence, with the objective and gradient norm measured on the full data:

```
argmin chars: objective 1.01207 via adam(0.1, 1500)
  ran 1500 steps, gradient norm 1.42e-02
  note: stochastic: fresh noise every step and minibatches of 256; ...
```

**Data in the program.** String literals name files, relative to the program:

```
C   = text("corpus.txt")          -- character corpus; text(path, "word") for words
V   = vocab(C)                    -- vocabulary size
D   = windows(C, 32)              -- (x, y): 32 tokens and the same window one step on
I   = images("digits", 28)        -- (x, y): 28x28 pixels in [0, 1]; subfolders are classes
T   = csv("iris.csv")             -- numeric table; text columns become category codes
A   = npz("arrays.npz", "X")
Dtr = train(I, 0.8)               -- deterministic split; test(I, 0.8) is the rest
```

Helpers: `inputs(D)`, `targets(D)`, `rows(D)`, `classes(D)`, `column(T, j)`,
`T[0..9]` (inclusive slices), `flat(x)`, `onehot(i, k)`, `standard(X)`,
`top(v)` (index of the largest entry). Text windows are cut from the token
stream on demand, so a large corpus is never copied. The same loaders are
available from Python in `sel.data` (`read_text`, `read_images`, `read_csv`, ...).

| Program | Check | Time |
| --- | --- | --- |
| next-character model from a text file, `adam ... batch 256` | the corpus's conditional entropy to 0.01 nats (full batch L-BFGS: 1e-4) | ~3 s |
| linear regression by `sgd ... batch 32` on 5,000 rows | least squares to 0.02 | ~2 s |
| image classifier from a folder (`images`, `train`, `test`, `flat`) | 100% held-out accuracy | ~2 s |

### v0.4: iterated selections (policy optimisation)

A recurrence whose step is a selection is an iterated optimisation, such as
GRPO, PPO, proximal-point methods or EM:

```
th[k] = @+[W: [C, K]] E[c ~ prompts] surrogate(W, th[k-1], c) - b kl(W, c)
th[0] = W0
th via adam(0.05, 4) iterations 40
```

Each step's selection runs its strategy (here 4 Adam steps), warm-started from
the previous iterate, and the whole loop compiles to one `lax.scan`.
`draw(P, G)` samples G outcomes from a discrete distribution (a policy); the
samples are fixed within a step and fresh across steps and prompts. `std` and
`var` are built in. Where blocks take one definition per line.

`examples/grpo/` has GRPO in 25 lines, a harness that runs variants (Dr. GRPO,
clip-higher, RLOO, KL, group size, an exact-expectation oracle) as one-line
edits, and the results: see `examples/grpo/README.md`.

### v0.5: two-variable function unknowns (PDEs)

`@[u: (R, R) -> R]` selects a surface, discretised as a tensor-product
Chebyshev series (`disc u: cheb(n, m)`); `int[x: a..b, y: c..d]` integrates
over the rectangle; `dx(u)`, `dy(u)` are partial derivatives (nest them for
higher order, and they work on any two-argument function). Boundary
conditions need no constraints: write `u(x, y) = g(x, y) + x (1 - x) y (1 - y) v(x, y)`
and the boundary values are exact by construction. Poisson on the unit
square solves in one Newton step and matches the exact solution to 2e-4
with an 8x8 surface (`tests/test_pde.py`). The flagship is
`examples/soapfilm/`: the minimal-surface equation -- a nonlinear PDE -- in
three lines, cross-checked against a finite-difference solve.
Not compiled (function unknowns
become stubs, as in 1-D).

### Not supported yet

Constraints in min-max games, differentiating through constrained inner selections or inner
selections over network parameters, neural discretisation of function
variables, and optimal transport's entropic objective at P = 0 (needs a
log-barrier or Sinkhorn strategy).

## The front end

```
python -m sel                         # REPL (shows Unicode rendering; :tree, :ascii toggle)
python -m sel examples/rosetta.sel    # check a file, print canonical ASCII
python -m sel FILE --unicode          # pretty-print in Unicode
python -m sel FILE --tree             # dump the syntax tree
python -m pytest -q                   # full suite (~90 s)
```

```python
from sel import parse, parse_expr, to_ascii, to_unicode, dump
tree = parse_expr("@ ||y - X ?w||^2 + l ||w||^2")
print(to_unicode(tree))   # argmin ‖y - X ?w‖^2 + l ‖w‖^2
```

## Layout

| File | Role |
| --- | --- |
| `sel/lexer.py` | Tokens with `space_before` / `glued_next` flags; `$` escapes, Unicode input and word aliases normalised to one ASCII spelling; statement boundaries |
| `sel/parser.py` | Pratt parser; prefix vs infix position resolves `\|\|`, unary minus, glued binders, `'` |
| `sel/nodes.py` | Frozen dataclass syntax tree (compares by value) |
| `sel/printer.py` | Minimal-parenthesis printer, ASCII and Unicode; both re-parse to the same tree |
| `sel/tree.py` | Indented tree dump |
| `examples/rosetta.sel` | Every example in the spec (48 statements) |
| `sel/evaluator.py` | Syntax tree to values: scoping, shape discovery, index binders, expectations, integrals |
| `sel/solvers.py` | Decision variables, strategies, Newton / L-BFGS / Adam / grid / Nelder-Mead, augmented Lagrangian, witnesses |
| `sel/values.py` | Runtime values: closures, modules, Chebyshev function variables, data sets, selections |
| `sel/program.py` | `Program` / `load`: run selections, evaluate expressions |
| `sel/data.py` | Loaders and helpers: `corpus` (standard corpora), `csv`, `npz`, `text`, `windows`, `images`, splits |
| `sel/compiler.py` | SEL to readable JAX source; `sel/_prelude.py` is the helper code it inlines |
| `examples/compiled/` | Generated JAX for the example files |
| `examples/hello/` | The hello world: Tiny Shakespeare, a bigram model and an MLP |
| `examples/transformer/` | A causal transformer LM in 30 lines; the causal mask is a softmin score, and the data is built so the held-out loss proves the mask works |
| `examples/soapfilm/` | A nonlinear PDE in three lines: the minimal surface over a wavy wire frame, cross-checked against a finite-difference solve |
| `examples/pendulum/` | A nonlinear ODE as an argmin: the damped pendulum's phase portrait, every trajectory sitting on an RK45 reference |
| `examples/zoo/` | Nine post-training methods (DPO, IPO, SimPO, ORPO, REINFORCE, RLOO, GRPO, Dr. GRPO, an exact oracle) in ~100 lines; variants are one-line edits, every loss is scipy-verified, and they all land on one reward-vs-KL frontier |
| `examples/learning.sel` | A character model and an image classifier trained from files |
| `examples/programs.sel` | Runnable programs (data from `examples/make_data.py`) |
| `tests/` | Golden round-trips, precedence tests, round-trip fuzzing, end-to-end runtime tests |

## Guarantees tested

* Every Rosetta statement parses, and `parse(print(t)) == t` for both printers.
* The ASCII form is canonical: printing a re-parsed tree gives the same text.
* 10,000 random trees per run (and a one-off 100,000 at depth 7) round-trip
  through both printers.
* Compiled code reproduces the interpreter, including parameter initialisation.
* Expectations over more than 65,536 rows are averaged in chunks of 4,096 with
  activations recomputed in the backward pass, so memory stays bounded (the
  MLP's full-data gradient peaks at about 450 MB rather than 2 GB); the result
  equals the unchunked average.

## Rules the implementation settled (beyond the draft spec)

* `.` (contraction) binds looser than juxtaposition: `f x . f y` is `(f x) . (f y)`.
* Infix `-` follows its spacing: `a - b` and `a-b` subtract; `f -x` (spaced
  then glued) applies f to `(-x)`.
* Binder bodies stop before comparisons (`st +[i] q[i] = 1` works bare), except
  `all` / `any`, which take the comparison in: `all[i] y[i] > 0` is `all[i] (y[i] > 0)`.
* A tensor juxtaposed with a function scales it: `p log p` is `p * log p`.
* A constrained selection takes every following comma item as a constraint:
  inside a call or tuple, write `f((@ x st a), b)`.
* `R`, `Z`, `B` are type names only after `:`; elsewhere they are ordinary
  names (so `R(l)` in the ridge example is fine). `E` is always reserved.
* `min`, `max`, `softmin`, `sum`, `prod` are binders only when glued to `[`;
  `argmin` / `argmax` are always operators. These word forms are what the
  Unicode printer emits, so its output re-parses.
* Definition indices may be values, for recurrence base cases: `s[0] = 0`.
* Type declarations are statements: `x : R[n]`, `D : Data[(R[n], R)]`.
* `--` always starts a comment, so `a--b` is `a` followed by a comment.
