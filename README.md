# sel: Selection Calculus

A small language in which optimisation and machine-learning programs are
written the way they are written on paper. A program states **what** is
chosen; a separate `via` line states **how** it is solved; and every answer
comes back as a **witness** that says how it was found and how far to trust
it. Runs on JAX; compiles to standalone JAX. Python 3.10+.

```
fit = @ ||y - X ?w||^2            -- least squares: choose w to minimise the residual
fit via lbfgs                     -- optional: how to solve it
```

The answer is not a number — it is evidence:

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

```
tune = @[l >= 0] ||yv - Xv R(l)||^2                          -- a hyperparameter, tuned by
                                                             -- differentiating THROUGH the
                                                             -- inner ridge solve R(l)

attn(Q, K, V)[i] = E[j ~ %[j; sqrt(d)] -Q[i] . K[j]] V[j]    -- softmax attention, exactly

dpo = @+[W: [C, K]] E[(c, w, l) ~ P]                         -- DPO; IPO, SimPO and ORPO are
        lsig(b (dlp(W, c, w) - dlp(W, c, l)))                -- one-line edits of this line

area = @[v: (R, R) -> R] int[x: 0..1, y: 0..1]               -- a soap film: the minimal-
         sqrt(1 + dx(u)(x, y)^2 + dy(u)(x, y)^2)             -- surface PDE as an argmin
```

Each of these runs, in [`examples/`](examples/), checked against an
independent reference — `numpy.linalg.lstsq`, closed forms, scipy, RK45,
finite differences — because a language whose programs *are* the math should
be held to the math.

<img src="examples/sel-cheat-sheet.jpeg" width="760" alt="SEL to math cheat sheet">

## Quickstart

```
pip install -e ".[test]"            # jax, numpy, scipy; pytest, pandas, pillow for the tests
pytest -m "not network"             # offline suite, a few minutes on a laptop CPU
python examples/hello/run.py        # hello world: a bigram model of Shakespeare, plus a sample
```

The hello world, `examples/hello/shakespeare.sel`, is a complete training
program — data, model, objective, solver, held-out evaluation:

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
program: see the **[example gallery](examples/README.md)**.

<p align="center">
  <a href="examples/README.md"><img src="examples/vortex/vortex.png" width="830" alt="3D Navier-Stokes Burgers-Rott vortex: inward spiral and axial stretching, with the swirl profile matching the exact solution"></a>
</p>

<table align="center">
  <tr>
    <td align="center"><a href="examples/maxwell/README.md"><img src="examples/maxwell/maxwell.png" width="410" alt="Maxwell in tensor form: the light cone found, not imposed"></a></td>
    <td align="center"><a href="examples/swarm/README.md"><img src="examples/swarm/swarm.png" width="410" alt="The swarm crossing: 15,732 pairwise constraints, exactly active through the crossing"></a></td>
  </tr>
</table>

| | What it shows |
| --- | --- |
| [`examples/bilevel/`](examples/bilevel/) | Differentiating **through** a solver: a damped oscillator identified through its own simulator, a hyperparameter tuned through an inner ridge solve, implicit MAML. Every answer is a closed form, and the compiled JAX matches the interpreter to the bit |
| [`examples/hello/`](examples/hello/) | A complete training program in 12 lines: Tiny Shakespeare, a bigram and an MLP |
| [`examples/transformer/`](examples/transformer/) | A causal transformer LM in 30 lines. The causal mask is just a softmin score, and the data is built so the held-out loss *proves* attention reaches back and the mask does not leak |
| [`examples/zoo/`](examples/zoo/) | Nine post-training methods — DPO, IPO, SimPO, ORPO, REINFORCE, RLOO, GRPO, Dr. GRPO, an exact oracle — in ~100 lines. Variants are one-line edits; every loss is verified against scipy; they all land on one reward-vs-KL frontier |
| [`examples/grpo/`](examples/grpo/) | GRPO in 25 lines, with a harness that runs the published variants as one-line edits |
| [`examples/soapfilm/`](examples/soapfilm/) | A nonlinear PDE in three lines: the minimal surface over a wavy wire frame, cross-checked against a finite-difference solve |
| [`examples/pendulum/`](examples/pendulum/) | A nonlinear ODE as an argmin: the damped pendulum's phase portrait, every trajectory sitting on an RK45 reference |
| [`examples/stokes/`](examples/stokes/) | Stokes flow: least dissipation subject to `div(u) = 0` *everywhere* — a constraint on a continuum, matching the manufactured solution to 2e-9 |
| [`examples/trefoil/`](examples/trefoil/) | The electrostatic potential of a charged trefoil knot: 3-D Poisson as an energy argmin over `w: (R, R, R) -> R`, cross-checked by a DST spectral solve |
| [`examples/optimizers/`](examples/optimizers/) | Optimizers written in SEL: step rules (`via rule(step)`) raced down the Rosenbrock valley, the rule machinery matching a hand-written recurrence to 1e-14 |
| [`examples/schrodinger/`](examples/schrodinger/) | Quantum eigenstates as selections: `argmin <psi\|H\|psi> st \|\|psi\|\| = 1`, excited states by one more constraint. Harmonic levels exact to 4e-12; the double well's tunnelling splitting matches an independent eigensolver |
| [`examples/orbitals/`](examples/orbitals/) | The same, in 3-D: the s, p, d shells of an artificial atom over `u: (R, R, R) -> R` (4,096 coefficients each, matrix-free Newton), drawn as electron clouds sampled from each solved orbital's own \|psi\|^2 |
| [`examples/transport/`](examples/transport/) | Entropic optimal transport by its concave dual — 4,000 dual potentials against a 3.96-million-entry kernel in ~2 s, the plan matching a log-domain Sinkhorn fixed point; the picture is the displacement interpolation carrying the language's `@` into its `λ` |
| [`examples/turing/`](examples/turing/) | Gray–Scott reaction–diffusion: two coupled matrix recurrences, 3,500 steps as one scan (~90 M cell-updates/s on a laptop CPU), matching a plain numpy loop to 4e-15 — and the feed/kill rates recovered to ten digits by differentiating **through** the rollout |
| [`examples/swarm/`](examples/swarm/) | 24 agents crossing a ring under 15,732 pairwise separation constraints (augmented Lagrangian): the crossing becomes a vortex, the closest pair rides exactly on `dmin`, and scipy's SLSQP reaches the same objective to nine digits on a small instance of the same program |
| [`examples/geodesic/`](examples/geodesic/) | The metric tensor is the program: a fan of 24 geodesics as **one** selection over `g_ab(x) v^a v^b` — lensed around a hill (scipy's geodesic-ODE solve 3e-5 away), then the same fan in the Poincaré half-plane, matching the exact circles and `acosh` distances |
| [`examples/maxwell/`](examples/maxwell/) | Maxwell's equations in tensor form: `d_mu F^{mu nu} = J^nu` and the Bianchi identity, solved for the field-strength tensor of a radiating dipole as one spacetime least-squares selection — the light cone found, not imposed; an independent FDTD solve agrees to ~1e-3 |
| [`examples/stories/`](examples/stories/) | A transformer learns English over lunch: 1.4M parameters on TinyStories, attention written as the softmin binder (`%[j] score` — the causal mask is just a large score), trained as one argmin over a 21M-character stream; the solved model equals an independent numpy forward pass to 1e-12 and beats every smoothed n-gram yardstick |
| [`examples/frontier/`](examples/frontier/) | The Markowitz efficient frontier as a family of argmins: variance minimized under fully-invested and target-return equalities, swept over targets; the long-only mandate is just a bound on the unknown, the tangency portfolio a one-line Sharpe argmax — every portfolio checked against its closed form (KKT, two-fund theorem, S^-1(mu - rf)) and scipy |
| [`examples/curves/`](examples/curves/) | Three calculus-of-variations classics as function-unknown argmins: the hanging chain (length as an equality on a second integral — matches the catenary to 1e-8), Fermat's ray pinned to a road by a for-all-x bound (free arcs obey Snell), and the brachistochrone (Newton, 8 iterations, PD-Hessian certificate — the cycloid that dips below its destination) |
| [`examples/wiener/`](examples/wiener/) | Stochastic calculus as selection: noise is a drawn vector, dynamics a recurrence (Euler–Maruyama without saying so), gradients flow through the sampled paths. The Kelly bet lands on Merton's (mu−rf)/sig², and a variance-optimal hedge — a 2-D Chebyshev trading strategy h(t, moneyness) plus a premium — rediscovers the Black–Scholes price and delta from Monte Carlo alone |
| [`examples/denoise/`](examples/denoise/) | The denoising family: Tikhonov, Laplacian, TV, Huber-TV and robust L1-TV on one phantom, one line apart. The quadratic two match exact DCT-II closed forms to 1e-8, the nonlinear three match an independent scipy solve to ~1e-11 in objective, and the L1 fidelity shrugs off the impulse spikes that pockmark every L2 method |
| [`examples/vortex/`](examples/vortex/) | The 3D Navier–Stokes Burgers–Rott vortex family: the azimuthal momentum balance as a least-squares residual over a Chebyshev circulation profile, three viscosities. Each matches the exact closed form (to 2e-13 at nu = 0.25), and the vortex-stretching spin-up — lower viscosity, tighter and faster core — comes out monotone, as asserted |
| [`examples/merton/`](examples/merton/) | Merton's consumption-portfolio problem three ways: a whole policy learned over sampled Wiener paths, the HJB equation as a least-squares system in three function unknowns, and the closed form. The verification theorem says they must agree — and they do: HJB recovers the Merton fraction to 5e-5, and the path policy matches the closed-form policy's value on fresh paths to 7e-4 |
| [`examples/blowup/`](examples/blowup/) | Finite-time blow-up of u_t = u_xx + u³ as a joint PDE + eigenvalue selection: the self-similar profile F(y) and its quantized eigenvalue lam solved together (`@[v: R -> R, lam: R]`), with `st` constraints picking each mode off the discrete ladder. All three modes match independent RK45 shooting — the positive bell to 7e-13 in lam |
| [`examples/nls3d/`](examples/nls3d/) | 3D supercritical NLS collapse: the complex self-similar profile Q(y) and BOTH nonlinear eigenvalues — peak amplitude A and collapse rate b, neither with a closed form — as one selection over four unknowns (`@[f: R -> R, g: R -> R, A: R, b: R]`), closed by an outgoing radiation condition. Three branches discovered from different starts, each confirmed by independent RK45 shooting (to 2.8e-8 in A) |
| [`examples/modern/`](examples/modern/) | A modern Transformer block — tied input/output embeddings (one matrix, used twice), rotary positions as plain cos/sin tables, grouped-query attention as `[groups, repeats]`-shaped parameters — on the order-2 Markov corpus. A numpy forward pass written from the formulas agrees to 1e-15, RoPE's scores come out Toeplitz, and one head locks onto exactly j = i−2 |
| [`examples/ct/`](examples/ct/) | Computed tomography in one file: Beer-Lambert, the Radon transform as a pointwise tensor, filtered backprojection as closed form, then the argmin that replaces it — count-weighted ridge and nonnegative TV, each one edit apart. The sinogram is closed-form ellipse integrals plus Poisson noise (no inverse crime); projector, FBP, ridge and TV all match independent NumPy/SciPy to ~1e-12, and TV halves the RMSE |

## Compiles to standalone JAX

```
sel compile examples/hello/shakespeare.sel -o hello.py     # runs without SEL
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

## What is guaranteed

* Programs round-trip: `parse(print(t)) == t`, fuzz-tested on 10,000 random
  trees per run, and the ASCII form is canonical.
* Every runtime claim is a test against an independent reference
  (`numpy.linalg.lstsq`, closed forms, RK45, scipy, count models).
* Compiled and interpreted runs match to machine precision, stochastic
  training included.
* Memory is bounded: large expectations evaluate in chunks with activations
  recomputed in the backward pass (`SEL_CHUNK` sets the chunk size;
  `SEL_F32=1` switches to single precision).

## Going deeper

* [GUIDE.md](GUIDE.md) — the language reference: every construct, the
  strategy options, the cookbook, and the rules that catch people.
* [NOTES.md](NOTES.md) — design notes and release history: what runs and how
  it is checked, how the runtime works, the front end and REPL, repository
  layout, and the rules the implementation settled.
