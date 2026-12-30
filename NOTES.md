# Design notes and release history

The front page is [README.md](README.md); the language reference is
[GUIDE.md](GUIDE.md). This file keeps the detail: what runs and how it is
checked, how the runtime works, release notes, and the rules the
implementation settled.

## circuit: the operating point was an argmin all along (2026-12-16)

SPICE Newton-iterates Kirchhoff and keeps rescue heuristics for when Newton
fails; circuit theory has had the variational answer since before the
simulator existed. examples/files/circuit walks four steps in: Maxwell 1873 (a
linear network's potentials minimise dissipated heat -- the ladder agrees
with the nodal solve to 0.0 and rides the continued fraction to the
golden-ratio conjugate), Millar 1951 (a diode bridge's co-content is
convex, so the solve carries a certificate -- and scipy's fsolve on the
same KCL equations genuinely diverges from the start (4, 2, 0.5), which we
pin in a test as the folklore made reproducible), .TRAN as one selection
(the rectifier's whole three-cycle waveform is a single function unknown;
matches stiff Radau to 2.1e-3, with the diode knee setting the spectral
bill), and the honest boundary: a tunnel diode's two co-content wells.
There the argmin picks depth and the circuit picks history -- the
cold-start ODE parks in the *shallower* well. Selection is not simulation
once the device remembers; bistability is the physics telling you where
variational methods end, not a solver bug. Scope line: no BSIM, no events,
no netlists; incidence matrices are data. Surprise of the day: the fsolve
failure wasn't staged -- it fell out of the first prototype run, with the
co-content argmin sitting at |KCL| = 6e-11 beside it.

## Running programs

```
python examples/files/make_data.py                                      # writes examples/files/data.npz
python examples/files/run_examples.py                                   # solve every example selection
python examples/files/run_examples.py programs.sel meta game            # or just some
python -m sel run examples/files/programs.sel osc --data examples/files/data.npz --via "lbfgs"
```

## What runs (all checked against independent references in `tests/test_runtime.py`)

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
| iterated rev-KL proximal steps (Newton inside the scan) | multiplicative weights to 1e-6 | ~1 s |
| Poisson on the unit square, `v: (R, R) -> R` | exact solution to 2e-4, one Newton step | ~8 s |

## How the runtime works

* **Values.** Tensors are JAX arrays. Selections are lazy values, solved when
  their witness is needed. Modules are constructors; each call makes fresh
  parameters, drawn at instantiation in declaration order. Distributions are
  data sets (`data(X, Y)`) and soft selections.
* **Shape discovery.** `?w` starts shapeless. The objective is first evaluated
  in discovery mode; the first operation pairing w with a tensor fixes its
  shape (`X ?w` gives w the length of X's rows), like a lazily initialised
  layer. Scalars are declared: `@[a: R]`.
* **Index ranges from usage.** In `+[i] f(x[i])` the range of i is the length of
  the axis it indexes, found with a probe; the body is then vectorised with `vmap`.
* **Strategies.** A `via` line or `run(name, via=...)` picks the solver: `newton`
  (`lsq`), `lbfgs`, `adam(lr, steps)`, `sgd`, `gda`, `grid(values)`, `nelder`;
  options `disc u: cheb(n)` (or `cheb(n, m)`), `seeds a..b` (multi-start),
  `batch B`, `samples S`, `iterations N`, `warmup W` and `decay cosine`
  (learning-rate schedules), and `measure N` (stochastic witnesses measure on
  N sampled rows instead of the full data). Without one, the default is Newton
  for small smooth problems, L-BFGS for networks or large problems, and grid or
  Nelder-Mead when the objective contains a constrained inner selection.
* **Constraints** (`st ...`, `@[l >= 0]`) use an augmented Lagrangian.
* **Witnesses** carry the method, iterations, gradient norm, constraint
  violation, multi-start spread, and notes (non-smooth objective, optimum on
  the edge of a grid, a stationary zero start that may be a saddle).
* **Precision and memory.** `SEL_F32=1` switches to single precision
  (results then match f64 to ~1e-6; witnesses stamp `[float32]` and are
  judged by f32 tolerances). Expectations over more than 65,536
  rows are evaluated in chunks of `SEL_CHUNK` rows (default 4,096) with
  activations recomputed in the backward pass; peak memory is one chunk's
  backward pass, and the result equals the unchunked average.

## Release notes

These notes run to v0.9. Releases since then are in [CHANGELOG.md](CHANGELOG.md).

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
  function theorem (`jax.lax.custom_root`), including under `vmap`. Newton
  takes least-squares steps, so gauge-singular Hessians (softmax logits) are
  handled. Nested problems default to gradient solvers; an inner selection
  *with constraints* still needs `grid` or `nelder`.
* **Min-max games.** `@[x] ^[y] f` (or `@+[x] _[y] f`) is solved by alternating
  gradient descent-ascent: `via gda(lr, steps)` (default) or `via adam(lr, steps)`.
* **Recurrences.** `s[t] = f(s[t-1], ..., t)` plus base cases `s[0] = ...` runs as
  `lax.scan`; lags `s[t-k]` need k base cases. `where` clauses reach inside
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
convergence, with the objective and gradient norm measured on the full data
(or on `measure N` sampled rows):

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

```math
\theta_k=\arg\max_{W\in\mathbb R^{C\times K}}\ \mathbb E_{c\sim\mathrm{prompts}}\Big[\mathrm{surrogate}(W,\theta_{k-1},c)-b\,\mathrm{kl}(W,c)\Big],\qquad \theta_0=W_0
```

```
th[k] = @+[W: [C, K]] E[c ~ prompts] surrogate(W, th[k-1], c) - b kl(W, c)
th[0] = W0
th via adam(0.05, 4) iterations 40
```

Each step's selection runs its strategy (here 4 Adam steps), warm-started from
the previous iterate, and the whole loop compiles to one `lax.scan`. A step
may also be solved exactly: `via newton iterations 25` runs Newton inside the
scan (differentiated with `custom_root`). `draw(P, G)` samples G outcomes from
a discrete distribution (a policy); the samples are fixed within a step and
fresh across steps and prompts. `std` and `var` are built in. Where blocks
take one definition per line.

`examples/files/grpo/` has GRPO in 25 lines, a harness that runs variants (Dr. GRPO,
clip-higher, RLOO, KL, group size, an exact-expectation oracle) as one-line
edits, and the results: see `examples/files/grpo/README.md`. `examples/files/zoo/` extends
this to nine methods across both the preference and policy-gradient families.

### v0.5: two-variable function unknowns (PDEs)

`@[u: (R, R) -> R]` selects a surface, discretised as a tensor-product
Chebyshev series (`disc u: cheb(n, m)`); `int[x: a..b, y: c..d]` integrates
over the rectangle; `dx(u)`, `dy(u)` are partial derivatives (nest them for
higher order, and they work on any two-argument function). Boundary
conditions need no constraints: write `u(x, y) = g(x, y) + x (1 - x) y (1 - y) v(x, y)`
and the boundary values are exact by construction. Poisson on the unit
square solves in one Newton step and matches the exact solution to 2e-4
with an 8x8 surface (`tests/test_pde.py`). The flagship is
`examples/files/soapfilm/`: the minimal-surface equation -- a nonlinear PDE -- in
three lines, cross-checked against a finite-difference solve.
Not compiled (function unknowns become stubs, as in 1-D).

### Not supported yet

Constraints in min-max games, differentiating through constrained inner
selections or inner selections over network parameters, neural discretisation
of function variables, and optimal transport's entropic objective at P = 0
(needs a log-barrier or Sinkhorn strategy as a *selection* — though Sinkhorn
itself is expressible today as a five-line recurrence, matching a numpy
reference to machine epsilon).

### v0.6: N-dimensional function unknowns

* **Function unknowns of any arity.** `u: (R, ..., R) -> R` is a tensor-product
  Chebyshev series (`ChebNFn`), contracted one axis at a time with Clenshaw;
  `disc u: cheb(n1, ..., nd)`, required explicitly for d >= 3. No new syntax:
  the type parser already read tuples. Checked against the separable exact
  solutions of 3-D Poisson and the space-time heat equation, and a manufactured
  biharmonic cavity.
* **The SEL prelude.** `prelude.sel` ships SEL definitions loaded under every
  program: `dx`, `dy`, `lap`, `lap3`, all written with the gradient binder
  (`dx(f) = \x y. '[x] f(x, y)`). The canonical partial derivative of any
  arity is `'[x] u(x, y, z)`; there is no `dz` and there will not be one.
* **Matrix-free Newton.** Above 400 unknowns the Newton step is solved by
  conjugate gradients on Hessian-vector products. With no `via`, a quadratic
  objective (constant Hessian, tested at two points) defaults to Newton --
  one exact step -- instead of L-BFGS.
* **Core budget** (roadmap section 5, pinned by `tests/test_budget.py`):
  33 syntax forms; 54 builtins, **down two** -- `dx` and `dy` moved from
  builtins.py into prelude.sel.

### v0.7: vector-valued unknowns and reading results

* **Vector-valued function unknowns.** `u: (R, ..., R) -> R[k]` is one
  Chebyshev series per component, sharing the `disc` line. Flagship: Stokes
  flow with the divergence-free condition written as a constraint,
  `st div(u)(x, y) = 0`, recovered to machine precision against a
  streamfunction manufactured solution.
* **Continuum constraints.** A constraint with free continuous variables holds
  at Gauss collocation points over the function unknown's domain (one point
  per Chebyshev coefficient per axis), through the same augmented Lagrangian.
* **Reading results.** `w.fn("psi")` reads a definition from the solved
  selection's `where` block, so a program never defines it twice;
  `p.fn(name, grid=True)` and `w.fn(name, grid=True)` evaluate elementwise
  over arrays (plotting), without changing what juxtaposition means in the
  language. `div`, `div3` and `curl` join the prelude as SEL definitions.

### v0.8: compile what runs

* The compiler catches up with the interpreter. Function unknowns of any
  arity compile (`cheb_fn`: the coefficient tensor plus Clenshaw); N-D
  integrals compile (`integrate_box`); min-max games compile to gradient
  descent-ascent as a single `lax.scan` (`gda_scan`), matching the
  interpreter's iterates to 1e-9; general inequality constraints compile to
  the same augmented Lagrangian (`solve_al`), and free-index constraints
  (MPC dynamics) compile to residual grids. The compiled prelude's Newton is
  matrix-free above 400 unknowns, like the interpreter's.
* The stub list in GUIDE section 10 shrank from "constraints, nested
  selections, games, function unknowns" to edge cases (bare `?w` inner
  selections, constrained games, continuum-collocated constraints).

### Witness round 2: integrals the solver can game

* A converged objective containing an integral is re-evaluated once at double
  quadrature; disagreement means NOT converged with an "integral is
  under-resolved" note. Found by the catenoid past critical separation, where
  the solver hid all the area between the last Gauss node and the wall and
  reported J = 6e-9 for a functional whose infimum is 1.
* `quad N` strategy option sets the Gauss-Legendre order (interpreter and
  compiled code); unresolved trailing Chebyshev coefficients on a `disc`
  unknown are flagged in the note.
* Concrete out-of-bounds indices and slices raise instead of silently
  clamping (JAX gather semantics no longer leak through); an iterated
  selection whose step count would read past a schedule fails before the
  scan. Function-valued recurrences fail with a clean SelError naming the
  coefficient-vector workaround, and the recurrence error message names real
  lags (u[k - 1], ...) instead of u[k-k].

### N-dimensional speed: separable grid integration

* An N-D integral whose integrand is pointwise in its coordinates now
  evaluates on the tensor quadrature grid by one Chebyshev design-matrix
  contraction per axis, instead of a per-point Clenshaw under vmap -- about
  n^2 less work and no per-point reverse-mode residuals. The gradient binder
  becomes a forward-mode jvp on integration axes, so nested '[x] ('[x] ...)
  derivatives ride along.
* Correct by construction: the first concrete evaluation of each integral is
  checked against point evaluation at sampled nodes and the verdict is cached;
  norms, dot products, vector components or genuine matrix products in the
  integrand disagree, get rejected, and fall back to the point path. The worst
  case is the old speed, never a wrong integral.
* Dense Hessians assemble from forward tangents in blocks of 8 (shared primal
  work, bounded memory) rather than one column at a time.
* The charged-trefoil Poisson benchmark: n=12 (1,728 unknowns) 351 s -> 8 s;
  n=16 (4,096 unknowns, the roadmap scale) solves in 13 s with the energy
  1.5e-5 from the independent DST reference.

### Witness round 3: conditioning is not flatness

* The curvature verdict no longer decides by eigenvalue ratio alone (a
  resolved spectral basis reaches lambda_min/lambda_max ~ 1e-9 while strictly
  convex, so any fixed tolerance misclassifies). Three stages: Jacobi scaling
  (D^-1/2 H D^-1/2 removes basis-induced spread, keeps true null directions
  null), a round-off tolerance (~1e3 eps N), and -- in the remaining grey
  zone -- two extra objective evaluations along the softest direction: a flat
  valley leaves f unchanged to round-off, a conditioned minimum rises, a
  saddle falls. Mildly negative eigenvalues near zero (an epsilon-converged
  gauge minimum) also go to the directional test instead of being called
  saddles.
* The grey-zone wording is honest: "the Hessian is badly conditioned
  (lambda_min/lambda_max ~ 3e-9); the minimizer may not be unique" only when
  the directional test could not run.

### Evaluating solved functions on grids (bug report 4)

* Scattered-point evaluation of a solved function unknown is now chunked
  (lax.map over blocks of 4,096 points), so memory is bounded by block x n^2
  instead of points x n^2 -- an 81^3 flattened-grid evaluation at n = 16 used
  to be killed at 7.6 GB and now adds ~0.1 GB.
* np.meshgrid arguments (each constant along all axes but one) are detected
  and reduced to broadcast axes, taking the separable Chebyshev path; the
  three forms -- broadcast axes, meshgrids, flattened points -- agree to
  ~1e-17 and GUIDE section 9 documents the broadcast form as the fast one.

### v0.9: gaps found in algorithmic stress tests (bug report 5)

Driven by the December 2026 stress-test report: optimizer tuning, a
boundary-layer PDE, multi-resolution attention, and the core of seven
published methods (SIGReg, differential attention, Muon, Tiny Recursive
Model, energy-based prediction, MeanFlow, block-sparse attention). Every fix
landed with a differential test in `tests/test_report4.py`.

* **Module parameters under a gradient binder are discovered.** `'[y]` now
  evaluates its body once in discovery mode, so a selection whose network
  appears only inside `'[y] En(x, y)` trains (energy models, score matching,
  gradient penalties). Checked against the closed-form optimum of a linear
  energy, and against the old `+ 0 En(x, y)` workaround.
* **`sg(x)`, stop-gradient.** Evaluates to `x`, contributes no gradient;
  compiles to `jax.lax.stop_gradient`. MeanFlow targets, the Tiny Recursive
  Model's detach, EMA and consistency targets write as ordinary selections
  over modules. No variants: `sg` plus recurrences covers them.
* **`where` after a binder body sees the binder's variables.** A definition
  that mentions a draw or index (`where r = pi(s)[a] / pold(s)[a]` under
  `E[(s, a) ~ buf]`) is evaluated inside the binder; definitions that do not
  stay outside, so the binder's own line (`x ~ D2` with `where D2 = ...`)
  still works. The guide's ppo pattern now runs as written.
* **`samples` (and `quad`) on the via line hold inside iterated selections.**
  They previously applied only on the non-traced path, so a three-draw
  expectation inside `th[k] = @[P] ...` tried to allocate 26.8 GB at the
  default 64 samples regardless of the strategy line.
* **Explicit recurrence range.** `W[k: 0..K] = ...` (the `[j: a..b]` form
  reductions already had), so scalar and matrix recurrences that index no
  data tensor need no `+ 0 tick[k]`. Works for pointwise definitions,
  single and coupled recurrences, and iterated selections (where it replaces
  `iterations N`). A range that runs past a schedule it indexes still fails
  loudly before the scan.
* **Explicit starts.** `via lbfgs start a: a0` (or `start a0` for a single
  variable) and `p.run("fit", start={"a": a0})`: continuation across sweeps,
  comparing solvers from one point, leaving symmetric saddles. The saddle
  notes name the syntax.
* **`topk(v, k)` (a 0/1 mask over the last axis), `sort(v)`, `concat(...)`**
  as builtins; `transpose` as a SEL definition in prelude.sel
  (`transpose(X)[i, j] = X[j, i]`). Block-sparse attention is
  `softmax(s + log(topk(s, k)))`.
* **Honest errors.** "nothing to choose" explains that an inner selection
  owns its variables and network parameters (and that differentiating
  through them is unsupported); aliasing a recurrence state in `where`
  (`y = ys[s-1]` beside `ys[s] = ...`) names the step index and the inline
  fix instead of "'ys' is defined in terms of itself"; a constraint whose
  body fails for its own reasons (a recurrence with no inferable length)
  surfaces that error instead of "free names that index nothing"; a direct
  minimax over an index gets a witness note suggesting the epigraph form.
* **`p.fn(...)` in a Python loop no longer re-solves per call.** Thunk values
  that read slots are cached against a store version stamp (invalidated by
  any solver commit), only while no solver mode is active. 2,000 scalar
  calls reading an iterated selection's last iterate: over 7 minutes before,
  ~0.1 ms per call after.
* **Core budget**: 33 syntax forms (unchanged; the recurrence range reuses
  `BindIn`); 58 builtins, **up four** (`sg`, `topk`, `sort`, `concat`) --
  justified above; none is expressible in SEL, and `transpose` from the same
  report went to the prelude instead.

### v0.9: step rules -- `via rule(step)` (the report's design question, option 2)

The report asked whether `via` should stay a closed list, name a SEL step
rule, or take a Python hook. Decision: the step rule. It fits the premise
that the program is the math -- the optimizer is now program text, compiled
with everything else -- where a Python hook would move it out of the program
and out of the compiled output.

* `fit via rule(step) steps 500`, with `step` a SEL function from
  `(x, g, state...)` to `(x', state'...)`. Applied to every decision tensor
  separately (Muon's `ns(m)` sees the weight matrix); each extra parameter is
  a per-tensor state, zeros to start, keeping its tensor's shape; a stateless
  rule returns just `x'`. Arity is the whole interface: no new syntax, no new
  builtins, no registry.
* The runtime keeps the gradient of the minibatched objective, fresh noise
  per step, the augmented Lagrangian for constraints, the stochastic witness
  (measured on the full data or `measure` rows), multi-start `seeds`, and the
  compile path (`rule_solve` / `rule_unrolled` in the compiled prelude; the
  step function compiles like any SEL definition). Iterated selections take
  `via rule(step) steps N iterations K`.
* Checked in `tests/test_rule.py`: a rule written with sgd's equations
  reproduces `via sgd` bit for bit, minibatch keys included, at the top level
  and inside an iterated selection; momentum, sign-update (Muon-shaped) and
  per-tensor-normalised rules match hand-written numpy loops to 1e-12;
  compiled output matches the interpreter; `warmup`/`decay` are rejected (a
  rule writes its own schedule) and malformed rules fail with named errors.
* `steps N` joins the strategy options (rule only; adam/sgd keep theirs as a
  second argument). Budget: unchanged -- a step rule is an ordinary SEL
  function, which was the point.

### v0.9: the sidecar config (`prog.sel.yaml`)

Three tiers, all first class: inline strings for exploration
(`run(via=...)`, `Program.edit/sweep`), a self-contained `.sel` whose via
lines make the witness reproducible from one file (every example), and for
lasting codebases a pure `.sel` with a sidecar `prog.sel.yaml` holding the
how. The sidecar binds to the program by *name* (selection labels), never
the reverse; drift is a hard load-time error in `edit()`'s voice; precedence
is call > sidecar > via line > defaults, and the witness records
`via_origin` whenever the sidecar decided. `python -m sel config FILE
--write` extracts the scaffold from the file's own via lines, so tier 2 ->
tier 3 is mechanical. Parsed by a strict YAML subset (`src/sel/config.py`),
so no YAML dependency; program-wide keys are just `seed` and `chunk` (the
`SEL_CHUNK` peak-memory knob, now also per-evaluator). GUIDE section 8;
`tests/test_config.py`.

### v0.9: float32 is a first-class mode, with the contract openly relaxed

`SEL_F32=1` existed as a raw dtype switch; what was missing was honesty
around it: deterministic solvers were judged by float64 bars they cannot
reach in f32 (false NOT-converged on good solutions; the old guide's
"stochastic solvers are the sensible choice" was the symptom), the
curvature probe emitted meaningless verdicts, and nothing said which regime
a result came from. Now: every solver tolerance routes through one
precision table (`values.PRECISION` -- gradient stop, stochastic
judgement, deep-stationarity, runaway floor/cap, violation bar, the AL's
escalation stop, scipy's gtol/ftol), the curvature probe is skipped in f32
(`curvature=None`), and every witness stamps `dtype` and prints
`[float32]`. The f64 values are bit-identical to the old literals, so
default behaviour is unchanged. Chosen over the certify-in-f64 design on
James's call: accept that the contract is voided, visibly, rather than
restore it with machinery (tests: `tests/test_f32.py`, in subprocesses --
the x64 flag is process-global).

### v0.9: module parameters warm-start by qualified name

`run(start={...})` used to reject module parameters ("only module
parameters"): their slots do not exist until the objective is first
evaluated. Dotted keys ("attn0.Wq") are now deferred past discovery and
applied to the instantiated slots before the start vector is packed, so a
witness's values dict round-trips into a fresh process -- save it with
np.savez, load it, pass it to start, and training resumes (checkpointing
across runs, extending a finished run by another hour). Unknown names and
wrong shapes stay hard errors listing what exists
(`tests/test_module_start.py`).

### v0.9: the `.` inner product is a contraction, and attention runs at JAX speed

The stories transformer trained ~8x slower than the identical architecture
hand-written in JAX (1,677 vs 222 ms/step f64; 1,073 vs 131 f32), and the
measurement pass peaked at 14 GB. The suspect list was long -- the
expectation-over-softmin, the unrolled head sum, the per-element vmap
composition -- and all of it was innocent: a bisection ladder of small
attention variants, compiled with `--xla_dump_hlo_as_text` and grepped for
rank-5 tensors, pinned the whole cost on one line. `contract` evaluated
`a . b` for same-shape tensors as `jnp.sum(a * b)`; under the nested index
vmaps of `q[h, i] . k[h, j]` the multiply broadcast to a
(batch, i, heads, j, dk) tensor -- 644 MB at stories scale, before the
backward pass -- and whether XLA fused it away depended on fusion luck.
The fix is `jnp.tensordot(a, b, axes=a.ndim)`: the same inner product,
but a dot_general, which vmap composes into one batched matmul.

Measured after (M3 Ultra, stories config, batch 64, L=128): 250 ms/step
f64 and 124 f32 against hand-written JAX's 222 and 131 -- parity in f32,
within 13% in f64 -- and 3.3 GB where 14 GB stood. Per-logit equivalence
with the numpy reference holds unchanged (association order shifts below
1e-9). `tests/test_contraction.py` guards the compiled shape: it dumps the
optimized HLO of a small attention block and fails on any rank-5 tensor of
real extent, so the broadcast can never sneak back.

### v0.9: the AL solves per-unit, whatever the objective is priced in

A ChatGPT-written production plan (costs in dollars: a cost gradient near
50 against constraint rows near 1) stalled the lbfgs augmented Lagrangian
at a violation of 1e-3 and earned the "constraints appear infeasible"
note -- on a feasible, convex QP. The imbalance was pure units: the inner
solver's relative tolerances were calibrated to the dollar-sized
objective, so the penalty's gradient drowned. The AL subproblem is now
scaled per-unit internally when the objective is clearly out of scale --
its size at the start, judged by value and gradient (whichever is
larger), past a threshold of 32, rounded to an exact power of two -- with
multipliers in scaled units and the reported objective and violation
untouched. The threshold and the power of two matter: a needless 1/6 on
an already well-scaled toy flipped a marginal float32 verdict on Linux
but not macOS, so a well-scaled program's arithmetic is now untouched,
bit for bit. The same program then converges to violation 3e-7 in fewer
iterations, and lands on an optimum that scipy's SLSQP misses from a cold
start (960.374 vs 965.403; restarted from sel's point, SLSQP stays put).
The witness advice stands for programs that can't be rescaled internally
(stochastic AL keeps its own dynamics), but the common case -- someone
pricing an objective in natural units -- now just works.

### v0.9: bounds through the augmented Lagrangian, and an honest AL verdict

Writing the Markowitz example (`examples/files/frontier/`) surfaced two witness
problems on constrained solves, both fixed:

* **Simple bounds now pass through the AL to L-BFGS-B.** `@[w: [N] >= 0]`
  plus equality constraints used to fall entirely to the augmented
  Lagrangian, which treated the bound as a penalty: iterates could go
  slightly negative, and the final gradient norm included the component a
  bound legitimately absorbs, so a correct solution at an active bound was
  reported NOT converged. `box_bounds(partial=True)` now extracts the
  simple-bound constraints and hands them to the inner L-BFGS-B, which
  projects iterates (the bound holds exactly: weights come back 0, not
  -9e-10) and judges convergence by the projected gradient -- the one that
  actually vanishes there. The bound's residual rows never activate, so AL
  semantics are unchanged.
* **The AL verdict comes from a polish solve.** The outer loop breaks on
  feasibility immediately after a multiplier update the last inner solve
  never saw, so its gradient norm measured multiplier lag; and by then rho
  has often escalated, whose stiffness caps what any line search can
  reach. One warm-started inner solve under the final multipliers at the
  initial mild rho settles the verdict: "converged" now means KKT
  stationarity. (A few iterations' cost, equality-constrained solves only.)

The example also reconfirmed the house rule from the zoo rounds: write
objectives in units where they are O(1) -- returns as decimals, not
percent -- because the convergence tolerance is relative to 1 + |f|.

### v0.9: examples/files/curves -- three variational classics, by Grok

Three calculus-of-variations programs written by Grok against the public
repo, folded in under the example convention with closed-form checks: the
hanging chain (length as an equality on a second integral; matches the
catenary to 1e-8 at every slack tried, 1.1 to 2.5), Fermat's ray over a
road (the for-all-x bound pins 28% of the span at bend 5; free arcs hold
the Snell invariant; the collocated bound dips ~1e-3 between nodes and
shrinks under refine), and the brachistochrone (newton, 8 iterations, PD
certificate; the cycloid to 5e-5 in time, on the dips-below-the-destination
branch that depth/width < 2/pi demands -- a sweep shows the overshoot
vanish exactly at that threshold). A reviewing lesson recorded for free:
the first check of the brachistochrone compared against the wrong cycloid
branch and declared the solver 19% too fast; the solver was right.

### v0.9: examples/files/denoise -- the denoising family, one line apart

Contributed whole: five variational image denoisers (Tikhonov H1, Laplacian
H2, isotropic TV/ROF, Huber-TV, robust L1-TV) on one 48x48 phantom, each a
one-line change of regulariser or fidelity term, all five solved by lbfgs
from `start u: y` in 1.5 s. The checks are the good kind: the two quadratic
methods match their exact 2D DCT-II spectral closed forms to 1e-8, the three
nonlinear ones match an independent pure-NumPy/SciPy L-BFGS-B solve to
~1e-11 in objective, and the structural claims are asserted, not narrated --
the L1-fidelity book takes 6x less impulse damage than the L2 one.
tests/test_denoise.py holds the compact versions.

### v0.9: examples/files/vortex -- an exact 3D Navier-Stokes family

Contributed whole: the Burgers-Rott stretched vortex, the classic exact
solution of the full 3D incompressible Navier-Stokes equations, at three
viscosities. The azimuthal momentum balance is a least-squares residual
over a Chebyshev circulation profile g(r) (boundary conditions built into
the ansatz), newton-solved in ~10 s for all three; each profile matches the
closed form (1 - e^(-gam r^2/4nu))/(1 - e^(-gam/4nu)) -- to 2e-13 in the
viscous regime -- and the physics claim is asserted, not narrated: vortex
stretching spins the core up monotonically as nu falls. The picture
integrates real 3D streamlines through the solved field.
tests/test_vortex.py holds the compact checks.

### v0.9: the second bug report -- equivalent programs must agree

Fifteen issues (SEL-1..15), all confirmed and all fixed the same day, with
`tests/test_bugreport2.py` holding one regression each. The report's theme
was a class our suite never covered: two *equivalent* programs giving
different answers. The fixes, by that theme:

* **Cached by source text** (SEL-1, SEL-6): the fast-integral verdict and
  the bare-N noise shape were memoised under the integrand's printed text,
  so `I(g)` approved the grid path for `I(h)`, and `f(1.0)` pinned the
  noise of `f(zeros(4))` to a scalar. Both keys now carry a fingerprint of
  what the body's free names are bound to -- functions by identity, tensors
  by shape (values change every iterate; separability and shape do not).
* **The wrong stationary point** (SEL-2, SEL-3): the differentiable inner
  solve and the compiled equality-constrained solve both ran undamped
  Newton, which lands on maxima as happily as minima. The inner forward
  solve is now damped Newton on f itself (Armijo, gradient fallback), the
  compiled path descends through the augmented Lagrangian first and keeps a
  KKT polish only when it does not increase f, and the outer witness
  re-evaluates its objective with the inner selection solved eagerly -- a
  disagreement marks it NOT converged and says why.
* **Settings that did not travel** (SEL-4, SEL-9): the sidecar is now read
  inside `strategy_plan`, so it holds for dependent definitions, sweeps,
  `edit()` and `sel compile`, not just `Program.run`; a top-level `run`
  stores its witness even under a `via=` override; and definitions
  downstream of a re-solved selection are rebound, so `pred` and `err` can
  never describe a different solution than the witness they sit next to.
* **Randomness** (SEL-5): every `draw(...)` call site folds its
  syntax-order number into its key, in the interpreter and the generated
  code alike, so two draws are independent samples, not copies. Recorded
  GRPO-style curves will shift: the stream changed.
* **The windowed split leaked** (SEL-7): `train`/`test` shuffled
  overlapping windows, so nearly every test target had been trained on.
  Windowed data now splits contiguously, dropping the straddling windows;
  plain data sets keep the seeded shuffle (image folders arrive ordered by
  class), and the guide now says which is which.
* **Honest verdicts elsewhere** (SEL-8, SEL-11): grid and nelder require a
  feasible point and a finite score before saying converged (a NaN on the
  grid used to win the argmin), and report `reason: search` instead of
  borrowing "gradient"; the domain, under-resolved-integral and
  non-smoothness scans now follow calls into program-defined helpers, so
  moving an expression into `J(u)` changes nothing. (A function unknown
  with no integral anywhere still defaults to the Chebyshev native
  [-1, 1]: a policy evaluated only at sampled points -- the wiener hedge,
  the merton policy -- has no integral to name, and the domain is printed
  in the witness either way. The equivalence bug was the helper-blindness,
  and that is what was fixed.)
* **The compiled gap** (SEL-10, SEL-12): the prelude's `contract` got the
  same one-line tensordot fix the interpreter got (the 4x attention gap),
  and `test_contraction.py` now checks the generated code's HLO too;
  compiled constant indices into known data are rejected at compile time,
  and an index ranging over two different lengths raises at run time
  instead of `min()`-truncating.
* **Small sharp edges** (SEL-13, SEL-14, SEL-15): a repeated Einstein index
  that shadows a defined name warns (one mention stays silent -- `w[T]` is
  the natural fixed-index reading); int8/16 and uint8/16 data widen to
  int32 on load, so uint8 wraparound cannot happen; `v[-3..-1]` means the
  last three entries; and `10^-3 x` now parses as `(10^-3) x`, the way
  `10^3 x` always did, with `10^(-3 x)` still available by parenthesis.

Computed indices under vmap (the tail of SEL-14) still clamp, JAX gather
semantics; the guide documents it now. That is the one deliberate remainder.

### v0.9: examples/files/wiener -- stochastic calculus as selection

The Wiener process fits the language with nothing added: noise is a drawn
vector (`E[z ~ N(zs, 1)]` -- the zeros vector shapes the draw, since shape
inference cannot see through a recurrence), the SDE is a recurrence in the
where block (Euler-Maruyama without saying so), and gradients flow through
the paths because continuous draws are reparameterised; `samples N` fixes
the noise, so plain lbfgs solves the sample-average problem. Two
selections, both checked against closed forms: the Kelly bet (3 lbfgs
iterations to Merton's (mu-rf)/sig^2, within Monte Carlo + dt error) and
a variance-optimal call hedge over an unknown *trading strategy*
h(t, moneyness) (2-D Chebyshev) plus a premium -- which rediscovers the
Black-Scholes price (0.3%) and delta (a few hundredths) from 2,048 sampled
paths, nothing in the program knowing either formula. The hedge's witness
refuses to certify the kinked payoff and says to check the solution
directly -- `check()` does, against reference.py and an out-of-sample
numpy book whose risk the hedge collapses sevenfold.

### v0.9: examples/files/merton -- one control problem, three routes, one answer

Merton's consumption-portfolio problem is the first example where two sel
programs check *each other*, with the closed form as referee. `policy.sel`
learns the whole policy -- allocation and consumption as 2-D Chebyshev
surfaces over (time, tanh(log wealth)) -- by maximising expected CRRA
utility over 4,096 reparameterised paths, the wealth recurrence written in
log space so positivity is structural rather than constrained. `hjb.sel`
solves the same problem as an equation: the HJB PDE, both first-order
conditions and the terminal condition as one least-squares residual over
three function unknowns, in scale-free variables (`V = -h(t, log W)/W`).
The verification theorem says the two must agree, and they do: the HJB
route recovers the Merton fraction to 5e-5 and the value surface to 1e-5;
the path route matches the closed-form policy's value on fresh paths to
7e-4 (beating it slightly, legitimately: it plays the discrete-time game).

Two lessons worth keeping. The joint HJB system is multimodal -- from a
cold start both lbfgs and newton certify *spurious* strict local minima,
and no reweighting or change of variables fixed that; what fixed it was
staging: start at the terminal condition (the one piece of the answer the
problem statement contains), let adam walk the residual from 5 to 8e-6,
then let newton certify (4e-10, positive-definite Hessian). The handoff
needed a public way to pass one witness's basis coefficients to the next
run, so `w["h"].coefficients` now exists. And a policy learned from paths
is identified only where the paths go: the checks quantify agreement on
the visited tube (10-90% wealth quantiles), because asserting anything
off-tube would be testing extrapolation the objective never saw.

### v0.9: examples/files/blowup -- a singularity's shape, found by selection

Finite-time blow-up of u_t = u_xx + u^3: near the singularity the solution
is self-similar, u = (T-t)^(-lam) F(x/sqrt(T-t)), and the profile F with
its rate lam solve a nonlinear ODE eigenvalue problem -- a *discrete
ladder* of (F_k, lam_k) pairs. The example solves profile and eigenvalue
jointly (`@[v: R -> R, lam: R]`), and uses `st` constraints as mode
selectors: a sign condition at one point picks the zero-crossing mode, a
window on lam picks the bell, a floor picks the hollow-core peak. Each
mode matches an independent RK45 shooting solve (the bell to 7e-13 in
lam). The same drop also caught a performance regression red-handed: the
first SEL-1 fingerprint keyed helper closures by object id, and since a
where-block rebuilds its closures on every objective evaluation, every
iterate missed the separable-grid verdict cache and fell down the
entangled path -- 15x the time and 10x the memory on report3's Dirichlet
energy (a 26 GB allocation that OOM'd CI). Closures now fingerprint
structurally: by syntax node, and recursively by what they capture.

### v0.9: examples/files/nls3d -- two nonlinear eigenvalues at once

The 3D supercritical cubic NLS collapses in finite time, and the profile it
collapses onto is complex: Q(y) = u + i w with a phase that winds at the
unknown rate b. Neither the peak amplitude A = Q(0) nor b has a closed
form -- both are nonlinear eigenvalues fixed by the outgoing radiation
condition L Q'(L) + (1 + i/b) Q(L) = 0. One selection carries four unknowns
(`@[f: R -> R, g: R -> R, A: R, b: R]`), with the origin behaviour built
into the parameterisation (u = A / (1 + y^2/4) + (y/L)^2 f, w = (y/L)^2 g
gives Q'(0) = 0 and Im Q(0) = 0 for free) and the radiation condition as a penalty. Three
branches fall out of three starting points, each confirmed by independent
RK45 shooting + root-finding on the radiation residuals: refined from the
SEL answer the root moves by 3.7e-3 (ground, the L = 10 window truncating
its slow tail), 4.2e-5, and 2.8e-8. The example also surfaced a verdict
gap: Newton could exhaust its iteration budget chasing the deep tolerance
with a gradient of 2.6e-9 -- three orders below the standard bar -- and
report NOT converged; the max-iteration exit now applies the same standard
judgement as the line-search exits, measured at the point actually
returned.

### v0.9: examples/files/ct -- the inversion as an edit away from the closed form

Computed tomography in one file: Beer-Lambert turns photon counts into line
integrals, the Radon transform is a pointwise 4-tensor (`A[v, t, i, j]`
with linear bin splitting), filtered backprojection is pure closed form (the
ramp filter as a convolution kernel written as a pointwise definition), and
then the argmin replaces it -- a count-weighted ridge (`via newton`, the
Hessian is constant) and a nonnegative TV reconstruction (`via lbfgs`, box
bound by projection), each one line from the last. The data avoids the
inverse crime: the sinogram is the closed-form ellipse line integral plus
Poisson noise, never the pixel projector's own output. Checks: the
projector matches a sparse NumPy build to 7e-15, FBP matches an FFT ramp
filter to 2e-16, ridge matches the normal equations to 6e-15, TV matches
scipy's L-BFGS-B to 3e-12 in the image, and the TV reconstruction halves
the RMSE of both FBP and ridge. A drop-in example (James's zip), folded in
as-is with only the test file added.

### v0.9: the condensate that invents a lattice -- the bec example

A pitch arrived fully formed (from one of the survey conversations) and,
unusually, survived verification almost verbatim: a rotating
Bose-Einstein condensate as a Gross-Pitaevskii energy minimisation over a
complex order parameter psi = u + i v, two coupled (R, R) -> R unknowns
on cheb(18, 18) with an integral norm constraint. The physics is the
showcase: nothing in the objective names a vortex, yet at omega = 0.88,
g = 80 the minimiser nucleates eight quantised zeros and arranges them
into a mirror-symmetric lattice -- spontaneous symmetry breaking and
topological quantisation falling out of @ and st. Ten seconds to solve;
violation 2.5e-10. The checks re-measure everything with none of the
solver's machinery: L2 norm by trapezoid rule (1.000000), the whole GP
energy redone with finite differences (gap 7.5e-4 from the witness
objective), and the circulation integral of grad arg(psi) around every
detected core = +1.0000, all co-rotating. The honest subtlety is the
seed: u = v = 0 is a stationary saddle and a symmetric start cannot
choose vortex positions, so the start is a slightly asymmetric Gaussian;
the count and geometry are then the minimiser's own. Tests run the full
solve (12 s). Likely the prettiest figure in the gallery: density with
eight punched cores, superfluid current circulating around each, and a
2 pi phase pinwheel at every core.

### v0.9: next-frame prediction -- the video example

James's bedtime prompt: "ponder next frame prediction, and video
encoders." The pondering became examples/files/video, because the codec round
left the exact right question: the decoder tax that killed the one-image
VAE amortizes over a clip's many frames, and temporal prediction is where
video codecs actually win. The motion estimate is itself a selection --
Horn and Schunck's 1981 energy, stated verbatim in video.sel over two
unknown [n,n] fields (first example with two unknowns in one @; lbfgs,
4 s at 192^2, matches an independent CG solve of the same quadratic to
2.5e-4 px). The clip is synthesized from the bundled portrait (pan + one
independently moving block) so true motion is known and every claim is a
check: three warp-and-relinearize rounds land 0.13 px median from truth
on background; warping the previous frame by the flow predicts the next
at 39.5 dB vs 20.8 for the zero-motion baseline -- slightly better than
warping by the exact motion, since the estimate absorbs resampling. The
codec arc repeats one level up: the P-frame residual costs 21% of an
intra frame at the same step, but a densely shipped flow field costs
more than prediction saved (asserted!), and the standard cure -- one
vector per 16x16 block -- keeps the win at millibits/px, bringing the
16-frame clip to 35% of all-intra. Flow fails at the motion boundary;
the error map draws exactly that square outline, and the caption says
so. Rates are single-step ideal-coder bounds; no spatial transform on
the residual -- the README names both limits.

### v0.9: what a real codec has that ours lacks -- measured

James asked whether the codec's losses were fundamental to VAEs or just
our engineering. Measuring the two cheapest missing pieces answered more
than expected, so they are folded into examples/files/codec with checks. An
ideal-entropy-coder bound (empirical symbol entropies) cuts the latent
rate 37-38% at identical quality on both images -- reported as a bound
because JPEG's measured files include their Huffman stage, so raw-bit
accounting shortchanges our side of the comparison. Optimal bit
allocation -- per-dimension distortion curves through the real decoder,
budget spent on their concave hull -- wins +0.03 dB, and the reason is
the finding: the ELBO's KL term whitens the latents during training
(stds 0.52..0.70, now checked), so a VAE learns JPEG's
quantization-matrix trick as part of its objective. Two traps worth
recording: one-bit-at-a-time greedy allocation strands dimensions,
because a centred dimension's first bit reconstructs at a cell edge and
measures worse than sending nothing (the hull's multi-bit jumps cross
that valley); and percentile clipping in the quantizer saturates PSNR at
any bit depth, because the clipped tail is exactly the high-contrast
patches. One genuine upset: with entropy coding, the one-image PCA
codec's all-in rate (262 kbit basis, not a 1.62 Mbit network) drops to
~0.13 bpp on the Unsplash photo, where the best JPEG that fits manages
28.5 dB against PCA's 30.4 -- the one-image codec beats JPEG at the
bottom of the rate curve, and run.py prints that comparison for any
--image.

### v0.9: a codec tuned to one image -- the vae example

James asked whether SEL could train a VAE into a 32x32 codec for the
patches of one big image. It can, in four lines of ELBO: the
reparameterised z = mu + sd * e uses the runtime's fixed-noise sample
average (the noise is just a data column paired with each patch), KL(N, N)
is the closed-form builtin, and adam trains the ~200k-parameter
encoder/decoder in 20 s. examples/files/codec counts every bit the codec would
ship -- quantised latents, 8-bit DC per patch, and the fp16 decoder
weights, since a codec tuned to one image ships its model. The measured
story, on matplotlib's bundled 512x600 Grace Hopper portrait: against PCA
at the same latent count and quantiser (the linear codec the nonlinearity
must beat) the VAE wins by +0.99 dB (22.71 vs 21.71 at 0.083 bpp of
payload, per-dimension min-max quantiser with the bit depth chosen by a
half-dB rule); quantisation to 5 bits costs 0.26 dB and fp16 weights cost
nothing; but the 1.62 Mbit decoder swamps the 25 kbit of latents on an
image this small, and JPEG spends the same all-in budget reaching 53.6 dB
-- JPEG wins outright, and the README leads with that. The real
measurement, on a 24-megapixel Unsplash photo (not checked in): the
weights amortise to 0.169 bpp all-in and the codec reaches 34.84 dB --
but the sign flips twice. PCA at the same budget gets 35.95 dB (smooth
photographic content is nearly linear; 4x more training does not close
it), and JPEG in the same 4.03 Mbit gets 41.24 dB. The run asserts the
VAE-beats-PCA margin only on the bundled default and reports the
comparison, whichever way it lands, on --image. The shipped
numpy decoder is held to SEL's own forward pass (decode.sel, weights as
data) to 2e-15, and tests pin the PCA margin, the quantisation/fp16
costs, and that the KL did not collapse the posteriors. Rates are counted
raw, no entropy coder: conservative in the codec's disfavour.

### v0.9: the salesman and the limits of relaxation -- the tsp example

The companion piece to paths, by request: where shortest path's LP dual is
exact, the travelling salesman's relaxation is not, and the example is
built to say so. tsp.sel is the Durbin-Willshaw elastic net as one
selection -- a closed ring of 2.5n points, each city pulling through
`logsumexp(-D[i, :] / (2 k^2))` (the log partition of the softmin `%[j]`
over ring points, and a showcase for the new mod, ':' and warm starts),
ring tension as `mean(seg)` -- annealed over 25 warm-started solves with
k shrinking x0.85 from 0.2. Measured, not claimed: on 40 cities the tour
is 0.4% longer than 2-opt's best of twenty restarts (and beats its best
of five); against brute force on ten 8-city instances it finds 4 exact
optima, averages 3.9% above, and on its worst instance converges 20.5%
long with visible crossings -- that instance is the third panel. A slower
schedule did no better on the small batch and found a worse basin on the
big instance (5.291 vs 5.217): the schedule is a hyperparameter, not a
refinement knob. Every tour is checked to visit each city exactly once,
and tests pin one hit (seed 2, equal to brute force at 1e-9) and one miss
(seed 4, more than 5% long), so neither half of the honesty story can
silently rot. Mid-anneal lbfgs stages sometimes stop on ftol; the run
reports how many and asserts the final stage converged.

### v0.9: pathfinding is an optimization problem -- the paths example

James asked, going to bed, whether A* and pathfinding are optimization
problems. examples/files/paths answers literally: on a weighted 4-neighbour
grid, the cost-to-goal field is computed twice in SEL -- as a Bellman
value-iteration recurrence (`V[k] = min(V[k-1], c + near(V[k-1]))`, a
closed form like ct's fbp, clamped indices making border cells their own
harmless neighbours), and as one argmax with an inequality per neighbour,
the linear-programming dual of shortest path. Dijkstra and A* sit in
reference.py as the independent algorithms. The checks came out stronger
than hoped: the recurrence hits its exact fixed point and equals Dijkstra
to 0.0, scipy's HiGHS on the same dual equals it to 0.0, A* agrees
exactly while settling 838 cells to Dijkstra's 993, the argmax lands 5e-5
away, and the greedy walk down the field pays exactly V[start]. One
design lesson worth keeping: pinning the dual field with `u[goal] = 0`
leaves a runaway direction -- shift the whole field up and only that one
equality objects, so the AL loses an n^2 : 1 race and diverges on small
grids. Like a transport potential the field is defined up to a constant;
making the objective gauge-invariant (`mean(u - u[gi, gj])`, no equality)
converges at every size tried, to 1.4e-14 at n = 16. TSP by elastic net
was discussed and deliberately left out: its relaxation is not exact, and
it deserves its own example with its own honesty story.

### v0.9: a real slice -- the dicom example

examples/files/dicom runs [examples/files/ct](examples/files/ct/README.md)'s program, byte for byte,
on a real DICOM CT image (James's dicom_ct.py, restructured into the
setup/solve/check/draw convention): the slice is converted from Hounsfield
units to attenuation, virtually re-scanned with sub-sampled line integrals
of the full-resolution image -- not the pixel projector being inverted, so
no inverse crime -- plus Poisson noise, and reconstructed at 64x64 from 90
views. Its reference.py single-sources the NumPy/SciPy solvers from
ct/reference.py, resized to the grid. On the default slice (pydicom's
bundled CT_small.dcm): FBP and ridge match their references to 1e-10, TV
matches scipy's L-BFGS-B to 6e-9 in the image, and the RMSE ladder reads
TV 36 < ridge 52 < FBP 61 HU. Research demo only, not for clinical use.
One find: ct/reference.py's FBP builds its odd-lag ramp mask from
`np.fft.fftfreq(M, 1/M)`, which is not exactly integer for some M (at
M = 196 it returns 97.000...03), so the mask silently goes empty and the
filter degenerates; the sizes both examples use are unaffected, and the
dicom test pins a size where the lags are exact. The witness verdict for
the TV solve sits on a knife edge (gradient ~2e-6 against a ~1.4e-6
threshold) and can read NOT converged while agreeing with scipy to 6e-9.

### v0.9: the basic builtins land

The December 2026 basic-builtins request (checked against 66bbbb4), all of
it, same day. New builtins -- the bar stays "cannot be written in SEL":
`mod` (floored, so `mod(-1, 5)` is 4; integers stay integers, so
`v[mod(i + 1, n)]` indexes; during range discovery it returns a safe 0, so
wrapped indexing never widens a recorded range), `floor`, `reshape`
(row-major, sizes as separate args, one may be -1, a mismatch raises
SelError), `len` (a static Python int of the leading axis, usable in
ranges), `logdet` (slogdet; NaN when the determinant is not positive),
`atan2`, `erf`, `log1p`, `expm1`. One-argument `max(v)` / `min(v)` now
reduce, as the GUIDE always claimed; two arguments stay elementwise.
Everything expressible went to `prelude.sel` instead: `eye diag trace
outer cumsum roll tan sinh cosh`, each one line. `x % 3` now says `'%' is
the softmin binder; for a remainder use mod(x, n)`. `floor` and `mod`
joined KINKED with their own witness note: the objective is piecewise
constant there, a zero gradient means nothing, use nelder or grid --
so `@[z: R] (floor(z) - 3)^2` no longer certifies z = 0. Inside an index
expression (`u[mod(i + 1, n)]`) they wrap a bound integer, not the
unknown, so there the warning stays silent.

Two finds along the way. First, turing now builds its periodic Laplacian
in SEL -- `(j = mod(i + 1, n)) * 1.0 + (j = mod(i - 1, n)) - 2 (i = j)`
equals `laplacian_matrix(48)` exactly, and the example still recovers
(f, k) to ten digits. Second, the request's logdet probe ("witness said
NOT converged, worth a look") unpacked into two true facts: over a full
unconstrained matrix, tr(PS) - logdet(P) really is a saddle at inv(S) --
det(I + tJ) = 1 + t^2 along a rotation, so the objective is unbounded
below -- and the witness's refusal is correct; but the symmetric
parameterisation stalled in lbfgs because a trial step off the
positive-definite cone returned +inf, and scipy's Fortran line search
interpolates with the number it is given, poisoning its arithmetic so it
aborted at the start instead of backtracking. Domain cliffs are now
reported as a large finite value; the symmetric logdet fit converges to
inv(S) at 2e-10, and any log-barrier objective benefits.
`tests/test_builtins_request.py` holds all of it, and its last test
scrapes GUIDE's built-ins table and runs a sample for every name, so a
documented name that stops working fails the suite.

### v0.9: the gallery, reviewed

An outside read of the example pages: the work was hidden by the order and
the absence of code. The gallery (examples/README.md) is now grouped by
subject -- physics and PDEs, imaging, geometry and motion, finance,
learning, solvers -- leads with the strongest pictures, carries 2-5 lines
of SEL under the top picks (soapfilm's whole problem, the denoise family,
the vortex residual, the ct pair, the turing recurrences, the transport
dual), and each caption is one sentence plus its one check. The front
README's table shrank from 28 rows to five plus a link. Six pictures fixed
(zoo's label pile-up, frontier's and bilevel's legends, trefoil's clipped
floor, geodesic's white space, modern's title collision) and the heavy ones
quantized to 256 colors -- visually identical, 9.2 MB down to 5.9 MB.

### v0.9: the feature requests from the example builds

Four asks from writing denoise, vortex, blowup and nls3d; two turned out to
exist already (`newton(80)` caps iterations, and SEL-23 had just taught
integral bounds to read through helper parameters), and the rest landed:

* **Chained solvers.** `fit via adam(0.05, 500) >> newton`: each stage
  starts where the last stopped, reusing the `>>` pipeline operator. The
  closing stage sets the verdict, so a stochastic step budget (converged
  None) becomes a convergence certificate, and `lbfgs(100) >> newton` is
  the staging idiom for a hard landscape in one line instead of two runs
  and a coefficient handoff. Stages come from adam, sgd, lbfgs, newton;
  the compiler emits one `solve` call per stage, threading the parameters.
* **Whole-axis slicing.** `:` in an index keeps the axis:
  `ux(u) = u[1..N-1, :] - u[0..N-2, :]` writes a forward difference with
  no Python-built matrices. One new node (`All`), printed as `:`, checked
  through the same bounds machinery as ranges on both paths.
* **`select(cond, a, b)`.** An elementwise conditional lowered to
  `jnp.where`: unlike the mask arithmetic it replaces
  (`c * a + (1 - c) * b`), a NaN or infinity in the unchosen branch never
  reaches the value. Huber in denoise is now one readable line.
* **Comma-separated starts.** `start A: 1.88, b: 0.92` parses; a comma
  followed by `name:` continues the previous option key.

Along the way the compiled path learned two things the interpreter already
knew: `start` values now compile into the init dictionary (compiled
`newton` used to begin at zeros even when the via line said otherwise, and
sat happily on saddles there), and the deterministic solvers' iteration
budgets (`newton(80)`) now pass through `solve` instead of being dropped.
`tests/test_featurereqs.py` holds all of it to interpreter/compiler
agreement.

### v0.9: definitions evaluate once per context, and the modern block ships

The modern-Transformer example (tied embeddings, RoPE, grouped-query
attention) took ~300 s to train 50 steps where the plain transformer took
2 s. The suspects -- RoPE's split tables, the head axes, SwiGLU -- were each
innocent: removing any one shaved only a fraction. Counting evaluations
found the real law: a where-definition's tensor was rebuilt on *every
reference* whenever values were traced, because the thunk cache refused to
hold JAX tracers. The rebuilds compound down a definition chain -- each of
`o`'s 2 builds evaluated `f`, each `f` evaluated `a` under its own vmap,
each `a` evaluated the four query/key tensors inside the attention binder --
so one loss evaluation built `qa` 192 times and the embedding row tensor
3,312 times, a multiplier that grows with exactly the depth that makes a
model modern.

The fix is a second thunk cache keyed by what can actually change a
definition's value while the store stays put: the store version plus every
evaluator mode a body can read (override tracers, noise and draw contexts,
the step key, discovery flags -- traced entries counted by identity). The
JAX trace itself is deliberately *not* in the key: a thunk computes from its
own environment, never from a referencer's index bindings, so the inner
vmaps its referencers open cannot touch its value -- keying on the trace
(the first attempt) was safe but over-fragmented, still rebuilding every
definition once per referencing vmap. With the identity key, every
definition builds exactly once per pass: the loss evaluation fell 53 s to
9 s and the 500-step training run to 8.7 s (about 40x), with the loss and
the trained objective matching the slow path to the last digit.

With that, `examples/files/modern` graduates from a parked `.sel` file to a full
example: a numpy float64 forward pass written from the formulas reproduces
the held-out loss to 1e-15; the parameter list proves the embedding is tied
(no unembedding matrix); on a constant input every head's pre-mask score
matrix comes out Toeplitz to 1e-14 (RoPE's relative-position property); the
held-out loss lands between the order-2 oracle and the bigram optimum, and
the mean attention picture shows one head locked on exactly j = i-1 -- one
back from the query, which is two back from the target: the query's own
character is already in the residual stream, so the head fetches only the
one before it. (The first write-up said i-2, reading the corpus rule's
offset where the picture plots the query's; a check and a test now pin the
locked head's diagonal.)

### v0.9: the third bug report -- fixes held to variants

Nine issues (SEL-16..24): one regression this report's own fixes introduced,
and eight variants of the first two reports' bugs that those fixes did not
reach -- called through a helper, called twice, with a zero coefficient, from
a poor starting point, or compiled. All nine confirmed and fixed the same
day; `tests/test_bugreport3.py` holds the regressions, each checking the
compiled verdict against the interpreted one where both exist.

* **The per-unit AL from a far start** (SEL-16, the regression): the scale
  was judged once at x0 and the verdict on the scaled subproblem, so a start
  far from the solution made the scale tiny and almost any point passed.
  The scale now follows the iterate (recomputed each outer round, multipliers
  carried to the new units), the polish repeats under freshly judged scales
  until self-consistent -- restoring feasibility with escalating-rho rounds
  if the long descent let it drift -- and the verdict and reported gradient
  are judged in the problem's own units (the unscaled Lagrangian gradient is
  the scaled one divided by the scale). A well-scaled solve passes through
  the polish exactly once, arithmetic untouched, so marginal float32
  verdicts stay put.
* **Draws through calls and rows** (SEL-17, after SEL-5): the site tag
  numbered syntax nodes, so one helper called twice -- or every row of an
  indexed definition -- repeated its samples. Calls to draw-reaching
  functions now fold their call site into the key, and indexed definitions
  fold the row index values, in the interpreter and the generated code
  alike, with identical streams (the key derivation is shared). Caching is
  untouched elsewhere: the context only engages where a draw is reachable.
* **The second split of windowed data** (SEL-18, after SEL-7): `train` on
  windows split contiguously but returned a plain data set, so the usual
  validation split (`train(train(D, .9), .9)`) shuffled overlapping rows and
  leaked every target. The parts are window sets over the matching slice of
  the token stream now -- same windows, still lazy -- so any later split is
  contiguous too.
* **Nested equality constraints** (SEL-19, after SEL-2): the inner solve was
  still undamped Newton on the KKT system, in both implementations. Both now
  descend an augmented-Lagrangian ladder first and keep the KKT polish only
  in the same basin; interpreted and compiled agree on value and verdict.
* **The grid verdict at a lucky binding** (SEL-20, after SEL-1): the
  fingerprint keys tensors by shape, so J(0) approved the fast path for
  J(1) when the zero hid a non-separable norm. The separability check is now
  judged at generic values -- every float the integrand reaches is
  randomized, closures rebuilt recursively -- so the verdict holds for the
  structure, not one binding. The structural key (and the 15x fix) stays.
* **A dependent selection** (SEL-21, after SEL-4): `g = @[q] (q - fit)^2`
  re-solved `fit` during its trace, describing a different solution than the
  witness `h = 1 + fit` sits next to. A solved inner selection that reaches
  nothing the outer solve is tracing (no overridden slot, every free name a
  plain concrete value) is now the constant its witness says it is.
* **Compiled bounds checks** (SEL-22, after SEL-12): only literal indices
  into data names were refused. Every emitted index now goes through a
  checked helper that raises at trace time -- shapes are static in JAX, so a
  concrete index into a computed tensor, a computed constant, and slice ends
  are all checked at zero runtime cost.
* **Helper scans' blind spots** (SEL-23, after SEL-11): `call_bodies` now
  binds a call's evaluable arguments to the helper's parameters (so
  `J(u, 10)` gives the domain [0, 10]) and follows calls without a depth
  cap (the seen set already bounds the walk). An integral whose range still
  cannot be read is an error naming the fix, not a silent [-1, 1]; a
  selection with no integral at all keeps the native interval (sampled-point
  policies).
* **Widening that stopped halfway** (SEL-24, after SEL-14): uint16 widened
  to int32, which overflows when squared -- 16-bit audio does exactly that.
  Small integers now widen to int64, in `to_value` and in the compiled
  data ingestion alike (tokens still load as int32 where memory matters).

The report's performance note is honored too: the implicit-differentiation
test is marked `slow` and deselected in CI (it is a retracing cost, recorded
below); after SEL-19's ladder it runs in ~90 s locally, down from ~230 s.

### The nested KKT path retraces: deferred to future work

**Resolved 19 Dec 2026, and the diagnosis below was wrong.** The outer solve
traces and compiles once, in about 3 s. The time went to the *eager* solves of
the inner selection, one during shape discovery and two in the closing checks:
`maybe_jit` runs nested solves uncompiled, and a constrained one fills JAX's
per-operation cache with some 3,000 single-use compiles (68 s for the first).
Constrained inner solves are now compiled, about 2 s each. The test below went
from 97 s to 15 s and is back in the default suite. Unconstrained inner solves
still run eagerly: for a small ridge problem that is 0.02 s against 0.07 s.

Differentiating an outer selection through an equality-constrained inner one
(custom_root over the KKT system) costs ~15 s per outer iteration at
cheb(8): the time is tracing/compilation, not the Newton steps (an early
exit on the residual changed nothing). The second bug report flagged the
test that exercises this (629 s on its 2-core box); the test now uses
cheb(8) -- the inner solution is a quadratic, so cheb(16) doubled only the
cost -- but the per-iteration retrace deserves a real look.

### Config and precision: deferred to future work

* ~~Per-program `dtype`~~ and ~~certify-in-f64~~ -- both shipped 19 Dec
  2026. The premise recorded here, that the x64 flag is process-global, was
  half right: it also has a thread-local scope (`jax.enable_x64`), so no
  dtypes had to be threaded through anything. `Program`'s methods enter the
  scope, `PRECISION` answers for whichever is in force, and `certify: f64`
  pairs a float64 program with a float32 draft of itself. `measure_at`
  judges the draft's point with multipliers of its own (least squares), so
  nothing the float32 solver believed is taken on trust. On unit-size
  least squares float32 stops at a gradient of 2e-6 to 4e-5, just short of
  the 1e-6 bar; the bar stays, and the witness says "measured".
* **jax-metal caveat, recorded.** Dormant, pinned to old JAX, missing
  primitives sel leans on (scan, checkpoint). f32 pays for itself on CPU
  regardless.
* ~~Attention-shaped expectations should compile to contractions~~ --
  done, and the diagnosis was wrong in an instructive way; see the v0.9
  release note on the `.` contraction below. The expectation and the
  head sum were never the problem: they already composed into
  dot_generals under vmap. The score dot was.
* **`sweep:` grids in the sidecar** -- declarative axes handed to
  `Program.sweep`; tasteful because sweep already defines the semantics.
  Config stays data: the moment it wants conditionals, it should have been
  a Python file (tier 3's other half).
* **`sweep()`/`refine()` and the sidecar.** Both consult the file's
  strategy lines today (explicit `via=` always wins either way); teaching
  `refine()` to start from the sidecar's via is pending.
* **No `env:` key.** Rejected for v1: mutating the process environment from
  a config file is spooky; `chunk` became a first-class key instead, and
  other knobs should do the same one by one.
* **Per-field merging.** A sidecar `via` replaces the whole line, by
  design; merging lr-from-here, steps-from-there was considered and
  refused (confusion outweighs convenience).

## The front end

```
python -m sel                         # REPL (shows Unicode rendering; :tree, :ascii toggle)
python -m sel examples/files/rosetta.sel    # check a file, print canonical ASCII
python -m sel FILE --unicode          # pretty-print in Unicode
python -m sel FILE --tree             # dump the syntax tree
python -m pytest -q                   # full suite
```

```python
from sel import parse, parse_expr, to_ascii, to_unicode, dump
tree = parse_expr("@ ||y - X ?w||^2 + l ||w||^2")
print(to_unicode(tree))   # argmin ‖y - X ?w‖^2 + l ‖w‖^2
```

## Layout

| File | Role |
| --- | --- |
| `src/sel/lexer.py` | Tokens with `space_before` / `glued_next` flags; `$` escapes, Unicode input and word aliases normalised to one ASCII spelling; statement boundaries |
| `src/sel/parser.py` | Pratt parser; prefix vs infix position resolves `\|\|`, unary minus, glued binders, `'` |
| `src/sel/nodes.py` | Frozen dataclass syntax tree (compares by value) |
| `src/sel/printer.py` | Minimal-parenthesis printer, ASCII and Unicode; both re-parse to the same tree |
| `src/sel/tree.py` | Indented tree dump |
| `examples/files/rosetta.sel` | Every example in the spec (48 statements) |
| `src/sel/evaluator.py` | Syntax tree to values: scoping, shape discovery, index binders, expectations, integrals |
| `src/sel/solvers.py` | Decision variables, strategies, Newton / L-BFGS / Adam / grid / Nelder-Mead, augmented Lagrangian, witnesses |
| `src/sel/values.py` | Runtime values: closures, modules, Chebyshev function variables, data sets, selections |
| `src/sel/program.py` | `Program` / `load`: run selections, evaluate expressions |
| `src/sel/data.py` | Loaders and helpers: `corpus` (standard corpora), `csv`, `npz`, `text`, `windows`, `images`, splits |
| `src/sel/compiler.py` | SEL to readable JAX source; `src/sel/_prelude.py` is the helper code it inlines |
| `examples/files/compiled/` | Generated JAX for the example files |
| `examples/files/learning.sel` | A character model and an image classifier trained from files |
| `examples/files/programs.sel` | Runnable programs (data from `examples/files/make_data.py`) |
| `tests/` | Golden round-trips, precedence tests, round-trip fuzzing, end-to-end runtime and differential compile tests |

## Guarantees tested

* Every Rosetta statement parses, and `parse(print(t)) == t` for both printers.
* The ASCII form is canonical: printing a re-parsed tree gives the same text.
* 10,000 random trees per run (and a one-off 100,000 at depth 7) round-trip
  through both printers.
* Compiled code reproduces the interpreter, including parameter initialisation
  and stochastic training runs (minibatch draws and reparameterised noise are
  derived identically).
* Expectations over more than 65,536 rows are averaged in chunks with
  activations recomputed in the backward pass, so memory stays bounded; the
  result equals the unchunked average.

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

## Where the transformer's fixed start-up goes (2026-12-19)

**Update 2026-12-20: `tax.py`'s two clocks now cover the same things, and it
reads 1.3x.** The twin's clock started after JAX was imported and SEL's
before, so SEL alone was charged about 0.7 s of import. Each clock now
covers its side's imports, building and training; reading the data is still
charged to SEL only. Three rounds: 1.29x, 1.30x, 1.33x (2.5 s against
1.9 s), where the old clocks read 1.91x the same day. Nothing in SEL got
faster in this change.

**Update 2026-12-20: with `SEL_CACHE` set, a repeat run takes 0.93 s.** About
half of a cold run is XLA compiling (0.94 s of 1.93 s in the table of the
day before), and JAX can keep that on disk. Three fresh processes each, the
example's 500 steps, JAX imported before the clock (Apple M3 Ultra, JAX
0.10.2): 1.77 to 1.90 s without the cache; with it 1.82 s on the first run
and 0.93 s on each later one, the same objective to the last digit. The
hand-written twin in `tax.py` takes about 1.2 s and has no cache. The first
run is not faster, so THESIS T5 as `tax.py` measures it, one cold run, does
not move; what is left of a cold run after the cuts below is the compile
itself and the witness's full-data measurement.

**Correction, the same day: the per-step claim was wrong.** The JAX twin in
`tax.py` called its compiled step from a Python loop, while SEL trains inside
one compiled loop, so the "0.68x per step" reported for SEL was the twin's
dispatch cost. With the twin in `lax.scan` a SEL step costs about 1.3x the
twin's (1.2x to 1.5x between rounds), and the ratio at 500 steps is about 2.1x, not 1.83x. Twin times below
are from the old loop; the split of SEL's own time is unaffected.

**Update, the same day: cuts 2 and 3 below are in, and setup takes 0.69 s
instead of 1.67 s.** Discovery now runs on abstract unknowns, with data and
constants still computed for real. Starting values are drawn in one compiled
function, bit for bit as before. An objective that needs an unknown's actual
value, such as one with an inner selection, goes the eager way. In all, 72
compiles instead of 127 and 1.89 s instead of 2.86 s (median of three). By
`tax.py`'s own clock the ratio at 500 steps is 1.83x, down from 2.5x and still
over the 1.5x bar. The rest of this section is the measurement before that.

`examples/files/transformer/tax.py` finds about 2.1 s of fixed cost over the
hand-written JAX twin. `startup.py` beside it splits the SEL side. Median of
five fresh processes at the example's 500 steps, seconds (Apple laptop):

| phase | trace | lower | compile | rest | sum |
|---|---|---|---|---|---|
| load (read, parse, bind) | 0.00 | 0.01 | 0.01 | 0.01 | 0.03 |
| setup (find unknowns, shapes, starts) | 0.03 | 0.19 | 1.39 | 0.06 | 1.67 |
| train (500 steps) | 0.16 | 0.04 | 0.18 | 0.15 | 0.52 |
| measure (full-data objective and gradient) | 0.18 | 0.03 | 0.20 | 0.15 | 0.56 |
| witness (the rest) | 0.00 | 0.01 | 0.05 | 0.01 | 0.07 |
| sum | 0.37 | 0.28 | 1.83 | 0.38 | 2.86 |

Training is not the cost, and neither is the witness. Over half is `setup`,
and that is XLA compiling 110 small operations one at a time: shape discovery
(`Evaluator.discover`) runs the objective eagerly, so each operation and shape
it meets is compiled, used once and dropped.

**`tax.py` overstates the gap.** `import sel` does not import JAX, so the SEL
cell's clock includes 0.75 s of importing it; the twin imports JAX before its
clock starts. Five runs each: SEL 3.60 s as `tax.py` times it, 2.85 s with the
imports done first, twin 1.41 s. Counted alike the ratio is 2.0x, not 2.5x:
still over the 1.5x bar, which needs 2.1 s, or 0.74 s less. `tax.py` and the
recorded status are left as they are; changing a published comparison in our
own favour deserves a second reader.

Candidate cuts, largest first. The savings are the time now spent there, so
they are upper bounds; none has been tried except the cache.

1. **A persistent XLA cache.** Setting JAX's own
   `JAX_COMPILATION_CACHE_DIR` (with the minimum compile time set to 0) takes
   the second run from 2.85 s to 1.05 s with no change to SEL. It does nothing
   for a first run, and it helps the twin as well (1.41 to 0.44 s), so it makes
   start-up shorter and the ratio worse. Good for users, no answer to T5.
2. **Draw the starting values with fewer compiles: up to 0.76 s.** 23 of the
   110 compiles are in `Slot.initial`, mostly `jax.random.normal` once per
   distinct shape at about 0.1 s each. Any replacement must keep the draws bit
   for bit, or every seeded example changes.
3. **Discover shapes without computing: up to 0.59 s.** The other 87 compiles
   run the body for values that are thrown away. `jax.eval_shape` gives shapes
   alone, but discovery also solves inner selections and reads concrete
   values, so it needs an eager fallback.
4. **Measure once: some of 0.56 s.** The objective at the witness is traced
   and compiled apart from its gradient; `value_and_grad` gives both. The
   check at the starting point would still need the objective alone.

Cut 2 alone would only just reach the bar, and only if all of it were saved.
Cuts 2 and 3 together leave room.
