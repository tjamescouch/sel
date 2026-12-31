# Changelog

## Unreleased

- **Fixed: evaluating an integral first no longer hides the quadrature.**
  `s = int[t: 0..1] 1/sqrt(t)` evaluated before `fit via newton` left the
  default rule cached in `s`, so the solve and the requadrature check both
  read that number and the witness certified `x = 1.9865` against a true
  integral of 2. Integral definitions now stay live across `quad N` and the
  doubling check, the same way sample-count definitions already did.
- **Fixed: a compiled solve now re-checks integrals at double quadrature.**
  The interpreter already refused an under-resolved integral; compiled
  `info["converged"]` stayed `True` on the same problem.
- **Fixed: a function unknown's domain, inferred from an integral, must be a
  finite interval `lo < hi`.** A reversed or infinite range used to become
  the Chebyshev interval and the solve ran away.
- **Fixed: integral limits must be finite.** `int[t: 0..inf]` returned `nan`.
- **Fixed: `quad N` and `samples S` must be whole numbers ≥ 1.** `quad 0`
  silently kept the default rule; `quad -4` raised a bare `ValueError`.
- **Fixed: if the doubled quadrature cannot be evaluated, the integral is
  reported as under-resolved** rather than treated as agreement.
- **Fixed: what `sel compile --strict` accepts now runs.** `y = g(0.5)` where
  `g` returns a selection's answer, and `psi(0.5)` where `psi` was solved for,
  compiled and then crashed; both work. A solved function's `psi()` is that
  function, not a dictionary of coefficients (`psi_solve()` still returns
  them). A definition cycle, a recurrence without its base cases and a call of
  a number are refused by name instead of ending in a `RecursionError` or a
  bare `TypeError`, and `s[t] = s[t-2] + 1` with one base case no longer runs.
- **Fixed: a variable's name could break the compiled program.** A recurrence
  that read a variable called `v` compiled to an `UnboundLocalError`, and so did
  other constructs with `value`, `carry`, `info`, `s`, `k`, `x`, `f`, `p` or
  `float`. The generated code's own names now start with an underscore, which no
  sel name can. A selection `x` beside a definition called `x_solve`, `x_init` or
  `x_objective` is refused by name: one replaced the other.
- **Fixed: two names never become one in a compiled program.** A name the
  generated code needs, or a Python keyword, gets an underscore there: `N`
  is `N_`. A program with an `N_` of its own now gets another underscore, and
  so do instances of modules called `a` and `a1`, whose eleventh and first were
  both `a10`.
- **Fixed: compiled, a program's own name wins over sel's, as it does in `sel`.**
  `zeros(n) = 4` still made zeros, `draw(a, b) = ...` still drew, and
  `y[i] = A[i, pi] v[pi]` summed over `pi`. sel's own definitions are not
  touched by the program's names: `sin(x) = x` changed `tan`, and `min = 2` was
  refused under `--strict` because `clamp` calls `min`.
- **Changed: a compiled selection no longer solves through a `via root`
  selection.** It was solved as a minimum there and could stop where the
  equation does not hold. `sel compile` refuses it, as it refuses `via root`
  elsewhere.
- **Changed: a definition whose name clashes with a helper of the generated
  code answers to its own name.** `top` was only `program().top_`; both work.
- **The conformance and adversarial suites also run compiled**, on every pull
  request (`tests/test_conformance_compiled.py`).
- **Fixed: a game was certified on a small gradient alone.** `@[x: R] ^[y: R]
  y^2 - x^2` was certified at the origin, the worst point for both players. A
  min-max answer now says `converged = False` where either player has a better
  move with the other's choice held, and is not certified where the objective
  has a kink; compiled, a kink makes `info["converged"]` `None`.
- **Fixed: a wrong certificate next to a near-inflection** (seed 158 of
  `poly1` in `tests/certfuzz.py`). A minimum is no longer certified where a
  point 1% away is lower by 100 times the rise between them, or more.

- **Changed: a computed subscript outside its axis raises.** `v[2 i]`,
  `v[idx[i]]` and `v[idx]` past the end returned the nearest entry with no
  warning. They now raise and name the subscript, the axis and its length, in
  `sel` and in compiled programs, in values, recurrences, integrals,
  expectations and solves. A program that relied on the old behaviour must say
  so: `v[clip(k, 0, len(v) - 1)]`. The two sides of `select(c, a, b)` are both
  evaluated, so guarding a subscript with `select` is not enough.
- **Changed: so do a column, a label and a NaN subscript.** On three columns
  `column(A, 5)` was the last one, `xent([1, 2, 3], 5)` was the loss of the last
  class, and `v[floor(0/0)]` was `v[0]`. All three raise, in `sel` and compiled.
  Values in range are unchanged, and negative ones still count from the end.
- **Fixed: solves over more than 65,536 rows on JAX 0.6.** With a subscript
  read from data they stopped with `NotImplementedError: Effects not supported
  in partial-eval of checkpoint/remat`, because of the check above. It is now
  made outside the part JAX recomputes. Known gap, on JAX 0.6 and 0.10: where
  the objective of an interpreted solve itself holds a derivative of such an
  average, as in `f(x) = E[(i, y) ~ D] (x v[i] - y)^2` and
  `@[x: R] (f'(x) - 1)^2`, a subscript out of range may go unnoticed. The
  compiled program refuses it.
- **Fixed: compiled subscripts.** `v[-3..-1]` compiled to an empty array, and
  an explicit range that a shifted subscript overran (`a[i: 0..2] = v[i+1]` on
  three entries) repeated the last entry; both now do what `sel` does. A
  recurrence that reads a tensor named `v` no longer crashes when compiled.
- **Fixed: a compiled solve could report `converged: True` at a saddle.** Where
  a constraint is tight but nothing presses on it (its multiplier is zero), the
  compiled saddle check held it as an equality and missed the way down on its
  open side: `x[0] x[1]` over the half disc `x[0] >= 0` stopped at the origin,
  objective 0, where `sel` gives -1/2. The compiled check now searches the cone
  those constraints leave, exactly for a few of them, and a constrained solve
  goes on from a saddle, as the interpreter's does. The interpreter had the
  same blind spot for simple bounds under `via lbfgs`, and is fixed too.
- **Changed: a compiled solve says `converged: True` only when a saddle was
  ruled out.** Where the check cannot be made (a non-smooth objective, float32,
  more than 2,048 unknowns) `info["converged"]` is now `None`, with the reason
  in `info["note"]`; it was `True`. `None` is falsy, so `if info["converged"]`
  reads it as not converged. `info["caveats"]` is new.
- **Changed: an inflection is not converged.** `x^3` stops at 0 with a zero
  gradient; the witness was already not certified, and now also says
  `converged = False`, in `sel` and compiled.
- **Language 3: a random stream the program carries itself.** `rng(seed, n)`,
  `rngstep(x)` and `rngunit(x)` are xorshift32 with specified bits, so a
  simulation gives the same numbers in sel, sel2metal and sel2rtl. A recurrence
  whose base is an rng state keeps it whole instead of turning it real. The
  core budget goes from 68 builtins to 70: sel has no xor, so `rngstep` cannot
  be written in it, and `rng` jumps tens of millions of steps. `rngunit` can,
  and is a prelude definition. sel2metal and sel2rtl do not have them yet.
- **Fixed: a compiled `where` block may list its definitions in any order.**
  `sel compile` emitted them as listed, so a recurrence that read a later one
  failed with `'y' cannot be used as a value here`. The interpreter was right.

## v1.5.0 — 2026-12-25

- **Changed: a subscript must be a whole number.** The interpreter cut a real
  subscript to its whole part without a word: `v[u[k]]` with `u = 0.5` read
  `v[0]`, and `v[x]` for an unknown `x` gave an objective whose gradient was
  zero. The compiled program raised JAX's `TypeError` for the same lines.
  Both now refuse a real subscript and say what to write
  (`v[u[k]]: a subscript must be a whole number, and u[k] is real; write
  floor(u[k]) to round it down`), and both accept one the program rounded
  itself: `floor(...)`, and sums, differences and products of that with whole
  numbers (`v[floor(k / 2) + 1]`, `v[2 floor(k / 2)]`). `v[4 / 2]` is refused:
  `/` gives a real. Whole subscripts (`v[k + 1]`, `v[2^k]`, `v[mod(k, 3)]`) are
  as before.
- **Adversarial programs**, `adversarial/`: 34 small programs written to
  break a solver (ill-conditioned, infeasible, unbounded, started on a saddle,
  overflowing), in the conformance suite's format, with `adversarial/run.py`
  and `tests/test_adversarial.py`. sel makes no wrong claim on any; the two it
  cannot solve are marked. Writing them found the integer-power bug, the
  "unbounded below" note and the size limit on the last check, all fixed above
  or below.
- **Fixed: above 2,000 unknowns a point that is not a minimum could be
  certified.** The last check, the search for a lower feasible point next to
  the answer, was skipped above 2,000 unknowns. `f = @[x: [n]] +[i] x[i]^3`
  stops at zero, an inflection: at `n = 50` the witness said so and was not
  certified; at `n = 2001` it was certified with no caveat. The search is now
  made at every size where there are no equality constraints, for the same
  few hundred evaluations (64 sampled axes and 16 random directions at four
  radii), without holding the directions or the candidate points in memory.
  With equality constraints the limit stays, because the search then needs
  their Jacobian. Problems of 2,000 unknowns or fewer search exactly as before.
- **The language is frozen.** `LANGUAGE.json` lists its surface (keywords,
  operators, builtins, prelude definitions, solvers, `via` options), written
  by `tools/language_surface.py` from the implementation's own tables, and
  `tests/test_language_frozen.py` fails when they differ. Nothing about the
  language changes; changing it now takes a pull request of its own.
- **A conformance suite**, `conformance/`: 107 small programs, each with what
  must be true of it, as data another implementation can run
  (`conformance/suite.json`). `tools/make_conformance.py` writes it and
  refuses a case sel does not pass; `tests/test_conformance.py` runs every
  case. Nothing random is in it.

- **Fixed: a whole number raised to a negative or a large whole power, over
  an index, was silently wrong.** `s[k: 0..12] = 10^(k - 6)` gave
  `-2017612633061982208` for 1e-6, and `2^k` wrapped past `2^62`; a scalar
  `10^(0 - 6)` was right. `^` on two whole numbers now gives a whole number
  only where the answer is one that fits, and a real number otherwise.
  Over an index, the index's range decides, before anything runs: the
  result is whole where the exponent cannot be negative and the largest
  answer in the range is below 2^53. So `2^k` and `2^(k + 1)` over `k: 0..4`
  are whole (and can index: `v[2^k]`), as `k^3` is; `2^k` over `k: 0..70` and
  `10^(k - 2)` are real throughout. The interpreter and the compiled program
  agree. And `0 / 0`,
  `1 / 0` and `0^(0 - 1)` between plain numbers are `nan`, `inf` and `inf`, as
  they are for arrays, where they raised Python's `ZeroDivisionError`.

## v1.4.0 — 2026-12-22

- **Newton takes exact steps up to 2,048 unknowns; the limit was 400.**
  Above the limit the step is found by conjugate gradients, which can stall:
  a 468-unknown convection problem on raw Chebyshev coefficients ran out of
  100 steps where it now converges in 21. **Answers can change** for problems
  between 400 and 2,048 unknowns: an exact step can reach a different
  solution from the same start. Five tests and two gallery examples
  (`convection`, `trefoil`) take the new path, and all still pass their
  checks. Newton
  is still the default only up to 400 unknowns.
- **`via root` solves equations.** `@[x] 0 st f(x) = 0`, a constant
  objective with equality constraints, is solved for a point where they
  hold, by damped Gauss-Newton on the residual. The witness says `a root`,
  or `not a root` with the largest residual. It refuses an objective that is
  not constant, inequalities and compiling. An outer selection can
  differentiate through a root with as many equations as unknowns.
- **A function's domain can be written in its type**: `u: 0..L -> R`,
  `u: (0..1, 0..2) -> R`. Until now the domain came from an integral in the
  objective, and with no integral the function lived on [-1, 1] without
  saying so. The range wins over any integral's limits. Give every variable
  a range or none. `R -> R` means what it did.
- **`acos` and `asin`**, defined in the prelude through `atan2`.
- **Fix: a boundary condition is sampled over the axis it is written on.**
  A free name in a constraint was matched to the function's axes
  alphabetically, so in `u(0, y) = 0` the name `y` ran over x's range. With
  `x: 0..1, y: 0..10` the condition held only for y in 0..1 and the solve
  still said converged: u(0, 10) came out 1.83 where it should be 0. A name
  now takes the axis of the argument it is written in. Nothing changes when
  every axis has the same range and resolution, which is why it stayed
  hidden; answers with boundary conditions on unequal ranges do change.
- **A nested selection is no longer differentiated at a saddle.** Its forward
  solve kept a Newton step that went downhill overall, which can still climb
  to a maximum along one direction, and the saddle it stopped on was used as
  the argmin with no word in the outer witness. The step now takes every
  curvature as positive, in the interpreter and in compiled programs, so
  answers that rested on such a saddle change. On a convex inner problem the
  step is the same.
- A compiled program says when an unconstrained nested solve stopped short of
  a stationary point at the answer: `info["inner"]`, and `converged` is false.
- **New example:** `flow`, 2D Navier-Stokes in vorticity form. Two shear
  layers roll up, pair and merge over 4,000 Runge-Kutta steps; an independent
  FFT solver agrees to 3e-4, and the viscosity is recovered from two
  snapshots by differentiating through 50 steps.
- **`SEL_CACHE=<directory>` keeps compiled code on disk.** A later run of
  the same program in a fresh process reads it back instead of compiling
  again: the transformer example goes from 1.8 s to 0.9 s on its second run,
  with the same numbers to the bit. Off unless set.
- **A float32 solve is no longer refused a certificate over its own rounding.**
  The search for a lower point next to the answer took one float32 step of
  the objective (about 1e-7 of its size) for a way down, on some machines
  only. A drop now has to exceed the rounding of the precision the objective
  is computed in; in float64 nothing changes.
- **A nested selection starts where its `via` line says.** `b via newton
  start z: 1.0` was dropped when `b` was solved inside another selection, run
  or compiled, so a problem with two basins could settle in the wrong one and
  report it as converged.
- Compiling refuses `inner ...`, a wrong `disc` and a wrong `start` on a nested
  selection, as running does.
- Compiling a selection solved `via grid(...)` or `via nelder` is refused. It
  used to compile and then stop with a `KeyError`.
- `w.problem.residuals()` follows names: `||r||^2 where r = y - X w` lists
  `y - X w`.
- The error for a data set of 2^31 rows or more asks for `measure N`, which is
  needed with `batch B` too.

- **Adam, SGD and step rules need less memory.** Each step now works in the
  buffers of the last one, in compiled programs and in the interpreter. The
  answers are the same to the last bit, and the start you pass in is kept.

- **`SEL_F32` accepts `true` and `false`** as well as `1` and `0`, and refuses
  anything else. `SEL_F32=true` used to run in double precision without saying
  so.

## v1.3.0 — 2026-12-20

v1.2.1 was tagged but never reached PyPI. This release includes everything
listed under it.

- **Strategy options that did nothing are refused.** `inner ...` on a `via`
  line was accepted and ignored; the error now says to name the inner
  selection and give it its own `via` line. `disc u: cheb(n)` must name a
  function the selection chooses, and the error lists them. Programs that
  carried such an option need it removed.

- **`disc` reaches an inner selection** that an outer one differentiates
  through. It was dropped there before.

- **A failure inside an inner solve reports its own cause** when its result is
  called as a function.

- **New examples:** `solitons`, four least-energy fields from high energy
  physics, and `reforming`, steam reforming as the least Gibbs energy.
  Twenty-five more examples define the `picture` that answers them.

## v1.2.1 — 2026-12-19

- **Large character corpora stream and page past $2^{31}$ tokens**: `WindowSet`
  and `Windows` store large token buffers in `f32`/64-bit offsets without
  32-bit index overflow, and `sel.data.test` is excluded from pytest
  collection.

- **`orbitals` runs in about a minute** and asks the right question. Its d
  orbital was the lowest state above only one of the three p orbitals, so the
  true answer was another p; newton stayed near its start and hid that. The
  constraints now leave one state per shell, and `via eigen` finds it.

- **A saddle check that proves nothing no longer certifies.** Unconstrained
  problems above 400 unknowns, and bounded ones above 2048, were certified
  when a one-sided search found no way down. The check is now exact up to 2048
  unknowns everywhere. Beyond that, or when it fails or is not run (an
  unconstrained float32 solve), the witness carries the caveat `saddle check
  skipped` and is not certified. `converged` is unchanged.

- **Compiled programs check curvature under bounds and constraints**, on the
  directions those leave free. They returned before the check and reported
  saddles as converged, contrary to what the 1.2.0 notes said. At a saddle
  `info["converged"]` is now False and `info["note"]` says why; a check that
  could not decide says so there.

- **`via eigen` refuses every unbounded coupling**: with a small real curvature
  beside it, a problem with no minimum was sometimes solved instead, depending
  on a rounding error.

- **Solved functions work after a float32 solve**: `w["u"](t)`,
  `w["u"].derivative(t)` and `w.fn(name)` raised a dtype error.

- **`w.problem.residuals()` lists every call** of a helper used on two data
  sets, and finds a difference whatever the order of its terms:
  `y - a x + b` was missed.

- **The equation verdict follows names into helpers.** A helper's own function
  was replaced by the caller's of the same name, a program function could pick
  up the helper's integration variable, and a satisfied equation read NOT
  satisfied.

- **Correction: a SEL transformer step is not faster than plain JAX.**
  `tax.py` timed its JAX twin from a Python loop. With both sides in one
  compiled loop SEL's step costs about 1.3 times the twin's, and 500 steps
  take about 2.1 times as long from a cold start.

## v1.2.0 — 2026-12-19

- **Two examples about pictures**: `raytrace` fits a ball's centre, radius and
  colour through a ray tracer, and shows why a picture cannot give its
  distance; `teapot` is a teapot of distance formulas with its renderer in sel.

- **Three examples about reading an answer**: `wells` (a certified minimum is
  not always the lowest), `ring` (every level from one `via eigen` solve) and
  `chirp` (residuals that name the missing mode).

- **Recurrences work on JAX 0.6 and 0.7 again**: reading one at the top level
  raised "Evaluation rule for 'empty' not implemented". CI now also runs on
  the oldest JAX supported.

- **The cheat sheet is generated** ([CHEATSHEET.md](CHEATSHEET.md), and a
  one-page PDF with each release). Every row is parsed, round-tripped and run
  against its mathematics by the tests, so it fails instead of drifting. An
  unknown option on a `via` line now lists the ones there are.

- **`w.problem` keeps the solved problem open for questions**: the objective
  and the constraint violation at any point, the curvature the saddle verdict
  rests on, and the squared differences in the objective at the answer,
  however the fit is written: `||y - f||^2`, `+[i] (y[i] - f[i])^2`, `E[...]`.
  `w.spectrum` holds every eigenvalue `via eigen` found.

- **A program can pick its own precision.** `dtype: f32` in the config runs
  that one program in float32 and leaves the rest of the process alone;
  `certify: f64` beside it judges the float32 answer once in float64 and the
  witness says whether it passed.

- **Optimizing through a constrained inner selection is about six times
  faster** (97 s to 15 s on the suite's example). The inner solve is compiled
  rather than run one operation at a time.

- **Saddles are caught on large problems**. Above 400 unknowns, or 256 with
  bounds, curvature was not looked at and nothing said so: a solve that
  started on a saddle was certified there. Unconstrained problems of any size
  are now searched for a direction of negative curvature, and refused if there
  is one. With bounds or constraints the check is exact up to 2048 unknowns,
  and a search beyond; a search can refuse but not certify a constrained
  solve. Compiled programs search too.

- **`via eigen` takes up to 8192 coefficients**, from 2048. `cheb(16, 16, 16)`
  solves in half a minute on a laptop and `cheb(20, 20, 20)` in a minute and a
  half, with 3 and 8 GB of memory. Large problems are assembled in blocks;
  nothing changes at 2048 and below.

- **Solves start sooner**. Finding the unknowns' shapes no longer compiles the
  objective one operation at a time. The transformer example's set-up falls
  from 1.67 s to 0.69 s. Starting values and results are unchanged, bit for
  bit.

- **A definition first used inside your own `jax.jit` works afterwards**. It
  was cached as that trace's tracer, and the next use raised
  `UnexpectedTracerError`.

- **`linspace` and `logspace` are exact where they can be**. An integer grid
  now lands on the integers: `linspace(1, 7, 4)` gave 4.999999999999999 for
  5, so a mask comparing two grids could be wrong at the boundary.
  `logspace(-3, 3, 7)` gives 100, not 99.99999999999994. Interpreted and
  compiled programs share one definition. Other grids can move by one bit.

- **A constraint that is not tight cannot carry weight**. A constrained solve
  was certified once it was feasible and stationary, which is not enough: a
  multiplier could sit on a slack constraint and hold the answer short of the
  optimum. A four-currency linear program was certified at half its true
  profit. Complementary slackness is now part of the solve and of the verdict,
  interpreted and compiled. A solve that cannot meet it reports NOT converged
  and says why.

- **Example: arbitrage**. The best trade in a table of currency quotes, and
  the fair prices that prove there is no better one.

- **A name defined twice says so**. Two plain definitions of one name
  (`a = 1`, `a = 2`, or two `f(x) = ...`) reported a malformed recurrence;
  they now report `'a' is defined 2 times`. A repeated base case
  (`s[0] = 0`, `s[0] = 7`) is refused. Before, the interpreter kept the last
  and compiled code the first.

- **A flat tail is not a determined value**. A scalar unknown whose
  objective descends forever toward an asymptote passes the gradient test
  wherever the slope drops under the tolerance, and that point was
  certified: a ridge penalty of 1e6 that means "ignore the training set",
  or `@[x] exp(-x)` at 23. After a converged solve for one scalar with
  |x| >= 1, the objective is now probed out to 10x. If it never rises and
  barely moves, the witness carries the caveat `unlocalized` and the
  measured change. `converged` stays true, `certified` is false.

- **The soap-film example certifies with budget to spare**
  (`lbfgs(100) >> newton`), also at `a = 0.6`.

- **Example: heavyfilm**. A soap film under its own weight, checked against
  a closed-form catenary and a triangulated film, up to the load past which
  none exists.

- **Review fixes F130 and the F110/F114/F84 third rounds**. via eigen
  refuses truly unbounded problems again: hard signals -- negative
  curvature below -1e-8 anorm or a coupling above 1e-4 anorm along a
  norm-null direction, both far above anything basis rounding produces
  (measured: |s0| <= 1e-13 anorm, |C| <= 3e-8 anorm across the nearly
  degenerate sweeps) -- refuse regardless of whether the norm's zero
  is exact, while soft signals still only refuse along exactly-absent
  directions and are dropped otherwise (F130, keeping F102 solved).
  The resolution certificate's Newton probe runs at every size: above
  64 unknowns the direction comes from conjugate gradients on
  Hessian-vector products, one gradient difference each, so padding a
  valley with clean coordinates no longer slips the stall past a size
  cap (F110); bec still certifies end to end. The runaway test gained
  a second probe that extends the whole travel from the start 10x --
  it keeps every affine constraint satisfied, so a constraint tying
  two growing coordinates together cannot switch the test off (F114).
  Helper-name pinning in the equation verdict recurses: a pinned
  definition's own names are pinned too when the helper would capture
  them (x = y under int[y]) or the caller shadows them (x = 2*c with
  unknown c), and a constant in the caller's where shadows the program
  for the caller only, never for the helper (F84).

- **Review fixes F110, F114, F115, and the F102/F84 remainders**. The
  float64-resolution certificate measures the objective's noise with
  the smooth part subtracted (curvature from the gradient's central
  difference, gradient and cubic terms by Simpson quadrature of the
  gradient), so a stiff valley's walls no longer inflate it until
  nothing is resolvable, and the certificate gained two refutation
  probes: a bounded L-BFGS-B restart and, for small problems, a
  Newton-direction line search on a finite-difference Hessian — a
  stalled point on a curved valley floor is refused, a point within
  noise of its minimum still certifies (F110). Slowly unbounded
  constrained objectives (−log(1+x²), −1e-7·x) are refused by a
  10×-stretch probe: if stretching the large coordinates keeps the
  objective falling while feasible, the iterates ran away (F114);
  a genuinely large solved answer is untouched. The tunneling example
  checks E1 against the reference (1e-8 up to a=3.6) and the parity
  bar is 1e-8, where cross-platform measurements actually land (F115).
  via eigen decides "the norm does not constrain this direction" by
  exactness — a variable the norm never mentions has an exactly zero
  B-action — so nearly-null directions of an ill-conditioned basis are
  dropped with the caveat instead of refused as unbounded; an extra
  variable beside a degenerate basis solves again (F102). The equation
  verdict pins a helper's free names to the program's own definitions
  even when the caller's unknown shares the name (judging nothing when
  it cannot), and a where-constant is carried wherever it stands in
  the where chain (F84).

## v1.1.0 — 2026-12-18

- **Review round 7 (F86-F100)**: via eigen handles the directions a
  norm cannot see honestly -- an absent variable is minimized over
  (Schur complement, exact), an ill-conditioned norm's nearly-null
  directions are dropped as before (eliminating them is a variational
  collapse; the gate is the eliminated component's own norm content),
  an indefinite "norm" and an objective unbounded along the free
  directions are refused by name, and the note claims a global optimum
  only when nothing was reduced. Witness.certified accepts numpy
  booleans (nelder, grid) and refuses when the saddle check along the
  constraints was skipped (a new caveat). sel compile refuses via
  eigen instead of silently substituting newton. xray weights each
  residual by its own reading (0.3% noise is relative; thick filters
  transmit 1.5%) and the smoothing pair is now 30/10000, spread 0.177.
  h2plus moves its wall to Xm = 12 (the energy is a true bound again,
  sign asserted), normalizes its density picture, and its far curve is
  solved in the test. helium's anion runs at quad 20 (same energy to
  1e-9, no 8 GB blowup) and four over-claims are corrected. slowrl
  runs a frozen-uniform control every time: the loss falls either way,
  so the pinned RL claim is the policy's concentration, not the fall.
  router compares routing to pooling per seed and measures the
  flattening cost it used to assert. Six generated files untracked,
  ignore rules and stale run commands follow examples/files/.

- **`via eigen`**: a selection of the shape `@[v] quadratic(v) st
  quadratic_norm(v) = 1` (plus homogeneous linear equalities, such as
  orthogonality to an earlier state) is solved as the generalized
  eigenproblem it is -- the global optimum of the discretized problem,
  with no starting point and no gradient bar. The shape is probed, not
  assumed: a constant, linear or higher-order term in the objective, an
  inhomogeneous or second quadratic constraint, or an inequality is
  refused with the reason. Numerically null directions of the norm form
  are dropped and reported (a caveat, so `certified` refuses), and the
  re-quadrature and basis-resolution checks apply unchanged. Helium's
  216-coefficient ground state: 98 s via lbfgs >> newton, 21 s via
  eigen, energies within 7e-9. Rolling it across aufbau's fifteen
  rungs hardened it twice: the eigenvector is rescaled so the unit
  norm holds to machine precision in the residual's own arithmetic
  (the whitening alone leaves O(eps * cond) slack, which masqueraded
  as a 3e-7 energy gain), and convergence is judged by the standard
  backward error resid <= 1e-10 (|A| + |lambda||B|) |y| (a residual
  against |Ay| alone collapses by cancellation at condition ~1e12,
  failing exact pairs). Twelve aufbau rungs now solve via eigen
  (~45 s, was ~2.5 min); the three the eigen witness refuses to
  certify stay iterative, and the 2e-4 subspace-restriction gap on
  the screened 3d is pinned as a check.

- **The binder decision** (James's letter, 17 Dec 2026, option 1): a
  sum, product or integral whose body reaches across an unparenthesized
  top-level `+`/`-` is now a parse error -- the greedy body silently
  multiplied a trailing penalty by the term count or the domain size,
  and the solve still said "converged". This amends 1.0.0's freeze, by
  the maintainer's explicit call, while there is little SEL code in the
  world; this release is the migration step, and 1.1.0 will flip
  `+ * int` to stop at a top-level additive (parenthesized programs
  mean the same thing under both rules). `E`, `min`, `max`, `softmin`
  and `lse` keep their greedy bodies: a trailing index-free term
  commutes out of them exactly, so they have no quiet failure. Two
  shipped examples were caught by the audit the change forced:
  `merton/hjb.sel`'s terminal weight was silently x1.4 and
  `nls3d/nls3d.sel`'s boundary penalty silently x(L - 0.05); both now
  state the weight they meant (pinned results moved imperceptibly, as
  the penalties are ~0 at the solution).
- **Equation evidence**: an objective that integrates squared residuals
  now reports each as an RMS over its domain, judged against the RMS
  size of the residual's own terms (unit-free), in the note and in the
  machine-readable `witness.residuals`. A pure least-squares equation
  gets a verdict ("satisfied" / "NOT satisfied (best fit only)" -- an
  unsatisfiable BVP used to read as plain "converged"); a mixed
  equation+data objective shows the numbers without a verdict, since a
  data term bends the solution away from the equation on purpose.
  Energies are left alone: only sums of squares qualify.
- **Symmetric minima are no longer saddles**: the confident-saddle line
  moved from -1e-8 to -1e-5 relative; the band in between goes to the
  directional probe. A 90-point Thomson solve (93 symmetry zero modes
  at ~-2e-8 relative) was a true local minimum branded NOT CONVERGED.
- The printer wraps additive reduction bodies in parentheses, keeping
  its both-outputs-re-parse invariant under the new rule.


## 1.0.0 — 2026-12-16

The language is frozen; 1.0.0 says so out loud. Programs that parse and
solve today will keep doing so: changes from here are additive (new
builtins, new solver chains, new examples) or diagnostic (better
warnings and witness notes), never semantic.

What stands behind the number:

- ~560 tests green on macOS and Linux, including the full example suite.
- 37 worked examples, each checked against an independent reference
  (closed forms, scipy/numpy reimplementations, classical algorithms),
  each drawing its picture from the solved program.
- Three rounds of external bug reports (SEL-1..SEL-24) closed, with the
  governing principle "equivalent programs must agree" enforced by test.
- Cross-platform convergence hardened: gauge freedoms fixed by
  construction rather than by AL equalities, platform-sensitive Newton
  basins routed through staged `lbfgs >> newton` solves, witness
  verdicts judged in the problem's own units.
- The last known silent-wrong-answer footgun retired: a derivative
  binder whose body spans `+`/`-` now warns (the whole sum is
  differentiated, which is almost never what the writer meant, and
  residuals written that way "converge" to constants). Parenthesize
  `('[x] f(x)) + ...` for a term, `'[x] (...)` for the sum.
- A release-day core audit (SEL-25..28) closed four ways meaning could
  be rediscovered from names, modes or example values:
  - a solve's modes (`samples`, `quad`) can no longer be cached into a
    global definition permanently; during the solve a referenced
    definition inherits the `via` line's modes, on its own it keeps its
    defaults, and the under-resolution probe now sees integrals behind
    definitions (SEL-25);
  - the compiler emits bounds and starts as expressions over the data,
    so `st x <= cap` compiled with `cap = 1` still clamps at 2.5 when
    run with `cap = 2.5` (SEL-26);
  - the interpreter and the compiled runtime share one
    `curvature_verdict`, so a saddle reads NOT converged in both
    (SEL-27);
  - strategy lines bind to the top-level definition, not to every
    selection sharing its name, and published solutions live in an
    overlay the program's own definitions never see (SEL-28).

## 0.9.0 and before

Prehistory: the language and solver stack grew alongside the example
gallery. See the git log.
