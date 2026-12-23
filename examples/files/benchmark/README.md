# Benchmark: SEL against each example's own reference

Most examples ship an independent reference: scipy, numpy or a hand-written
loop that solves the same problem, so the example can prove SEL's answer
right. This page times the two against each other, on the same machine,
and says plainly where the comparison is not fair and why.

## The cost of the abstraction, in three numbers

<!-- headline: python examples/files/benchmark/bench.py --headline -->
| what SEL costs | | how it is measured |
|---|---|---|
| **To start a program** | **1.8 s, once** | median over the 33 cases of cold minus warm: parsing, tracing and compiling |
| **On heavy work** | **1.3x hand-written JAX** | one training step of the stories transformer: 274 ms against 214 ms in float64, and 152 against 122 (1.3x) in float32 |
| **On small problems** | **79x a purpose-built solver** | median warm ratio over the 33 cases; most take the reference milliseconds, and there SEL's fixed work per solve (a general method, then its checks) is nearly all of its time |
<!-- /headline -->

SEL's cost is mostly fixed, per program and per solve, so one ratio cannot
describe it: it is small beside heavy work and large beside a millisecond.
The heavy-work figure is one program,
[`stories`](../stories/README.md#against-writing-it-by-hand), timed by
`examples/files/stories/step_time.py` into `step.json`; the other two come
from the table below. A test keeps this block equal to what the data gives.

```
python examples/files/benchmark/bench.py              # every case (about 20 minutes); writes results.json
python examples/files/benchmark/bench.py ring chirp   # some cases
python examples/files/benchmark/bench.py --table      # results.json as the table below
python examples/files/benchmark/bench.py --list       # what is compared, and what is not
python examples/files/benchmark/bench.py --headline   # the three numbers above
```

## How it is measured

- **Each side runs in its own fresh process,** so neither inherits the
  other's imports, JIT caches or warmed memory.
- **Cold** is the time from that process's first import to the first
  answer: what a user waits for. For SEL it includes parsing the program,
  tracing it and compiling it with JAX.
- **Warm** is the best of three further solves in the same process, on the
  same program: the steady state, once tracing and compiling are paid.
  Cold minus warm is SEL's one-time cost.
- **Both answers are compared,** with the example's own tolerance, so a fast
  wrong answer would show. Every row below agrees.
- **The inputs both sides share** (data, grids, quotes) are prepared before
  the clock starts, in a separate process when SEL computes them.
- **A SEL solve is more than the solve.** Every run also checks its own
  answer: the gradient test, the curvature verdict, and the saddle and bound
  checks. Those checks are what let
  it say *certified*. The references only solve. That difference is part of
  what the abstraction costs, and it is in every SEL number here.

## Hardware

SEL runs wherever JAX was installed for: the CPU, or a GPU when `jax[cuda]`
is present. numpy and scipy run on the CPU only. When JAX is on a GPU, a row
whose reference ran on the CPU compares two processors, not two ways of
writing the same mathematics: the table marks such rows with †, and the
header names the device. One reference, soapfilm's, uses JAX for its
gradient, so it runs wherever SEL does.

Precision matters too: SEL computes in float64 by default (`SEL_F32=1`
switches it), as numpy does. On a consumer GPU float64 is many times slower
than float32, so a GPU run in float64 can be slower than the CPU.

## Results

Measured on Apple M3 Ultra (32 cores), Darwin 27.3.0 (arm64); Python 3.11.9, JAX 0.10.2 on **cpu** (cpu:cpu), numpy 2.4.6 (accelerate unknown), scipy 1.17.1.

| case | problem | SEL cold | SEL warm | reference cold | reference warm | warm ratio | answers |
|---|---|---|---|---|---|---|---|
| ring | 16 energy levels of a tight-binding ring (16x16 eigenproblem) | 1.82 s | 39 ms | 0.22 s | 0.065 ms | 605x | agree: max abs diff 0.0e+00 (tol 1e-12) |
| lqr | 40-step linear-quadratic regulator, 2 states | 1.52 s | 0.42 s | 0.22 s | 0.41 ms | 1015x | agree: max abs diff 8.3e-14 (tol 1e-09) |
| chirp | nonlinear least squares, 160 samples, 8 parameters | 1.44 s | 0.52 s | 0.23 s | 2.2 ms | 237x | agree: max abs diff 2.7e-10 (tol 1e-06) |
| arbitrage | currency arbitrage LP, 4 currencies (16 unknowns) | 2.78 s | 0.31 s | 0.22 s | 0.61 ms | 503x | agree: max abs diff 2.8e-13 (tol 2e-07) |
| bell * | three lowest modes of a beaded string | 7.87 s | 4.66 s | 0.22 s | 4.1 ms | 1146x | agree: max abs diff 2.7e-06 (tol 1e-03) |
| blowup | second mode of a nonlinear eigenvalue BVP (Bratu-type) | 5.59 s | 3.46 s | 0.25 s | 26 ms | 135x | agree: max abs diff 7.2e-13 (tol 1e-08) |
| overdrive * | periodic steady state of a clipping op-amp circuit | 11 s | 8.77 s | 0.29 s | 67 ms | 130x | agree: max abs diff 1.0e-08 (tol 1e-03) |
| frontier | long-only mean-variance frontier, 8 assets, 12 target returns | 4.43 s | 2.09 s | 0.25 s | 25 ms | 83x | agree: max abs diff 3.8e-07 (tol 1e-05) |
| reforming | steam-reforming equilibrium, 13 temperatures x 2 pressures | 13 s | 11 s | 0.23 s | 6.8 ms | 1691x | agree: max abs diff 1.1e-05 (tol 5e-05) |
| skyrmion | energy of the hedgehog Skyrmion (radial profile BVP) | 4.62 s | 2.80 s | 0.26 s | 13 ms | 221x | agree: max abs diff 3.3e-11 (tol 1e-07) |
| swarm | 8 agents, 24 steps, collision-free (368 unknowns, ~700 constraints) | 10 s | 1.94 s | 0.95 s | 0.72 s | 2.7x | agree: max abs diff 5.6e-12 (tol 2e-06) |
| transport | entropic optimal transport, 2200 x 1800 points | 2.78 s | 1.00 s | 35 s | 35 s | 0.03x (SEL 35x faster) | agree: max abs diff 3.4e-09 (tol 1e-07) |
| turing | Gray-Scott reaction-diffusion, 128x128, 400 explicit steps | 2.58 s | 1.54 s | 0.28 s | 51 ms | 30x | agree: max abs diff 3.2e-15 (tol 1e-11) |
| flow * | 2-D Navier-Stokes, two shear layers, 256x256, 500 Runge-Kutta steps (to t = 5) | 6.60 s | 4.60 s | 5.19 s | 4.96 s | 0.93x (SEL 1.1x faster) | agree: relative difference 5.5e-05 (tol 1e-03) |
| video | Horn-Schunck optical flow, one frame pair (73,728 unknowns) | 3.98 s | 3.23 s | 0.49 s | 0.23 s | 14x | agree: max abs diff 2.5e-04 (tol 1e-03) |
| schmitt * | switching waveform of a comparator and a Schmitt trigger | 12 s | 11 s | 0.31 s | 82 ms | 130x | agree: max abs diff 1.5e-02 (tol 5e-02) |
| denoise | total-variation denoising, 48x48 image | 1.94 s | 0.19 s | 0.25 s | 16 ms | 12x | agree: max abs diff 4.5e-07 (tol 5e-03) |
| ct | CT reconstruction, 48x48: ridge then total variation | 5.77 s | 4.21 s | 0.88 s | 0.64 s | 6.6x | agree: max abs diff 2.9e-12 (tol 1e-05) |
| soapfilm * | minimal surface over a square, 48x48 | 4.54 s | 1.38 s | 0.85 s | 44 ms | 31x | agree: max abs diff 1.4e-04 (tol 2e-03) |
| paths-lp | shortest-path field on a 32x32 grid, as a linear program | 5.76 s | 4.69 s | 0.25 s | 22 ms | 216x | agree: max abs diff 4.4e-06 (tol 1e-04) |
| paths-bellman * | the same field by value iteration, 96 sweeps | 1.06 s | 53 ms | 0.23 s | 1.3 ms | 40x | agree: max abs diff 0.0e+00 (tol 1e-09) |
| rectifier * | half-wave rectifier transient, 801 time points | 3.54 s | 1.85 s | 0.40 s | 0.17 s | 11x | agree: max abs diff 2.1e-03 (tol 5e-03) |
| fano * | broadband matching network: minimax gain over a band | 1.41 s | 0.30 s | 1.12 s | 0.89 s | 0.34x (SEL 3x faster) | agree: max abs diff 3.4e-09 (tol 1e-05) |
| aufbau * | screened-atom 2p and 3p energies (radial eigenproblem) | 6.86 s | 3.07 s | 0.25 s | 28 ms | 110x | agree: max abs diff 1.2e-08 (tol 2e-04) |
| maxwell * | a dipole's field in 2+1-D spacetime, until half a light-crossing | 77 s | 74 s | 0.30 s | 71 ms | 1053x | agree: relative difference 1.0e-03 (tol 2e-02) |
| tsp * | travelling salesman, 40 cities: tour length | 11 s | 9.79 s | 0.49 s | 0.26 s | 37x | agree: relative difference 4.2e-03 (tol 1e-02) |
| pendulum * | a damped pendulum's swing from 2.4 rad over 20 s | 6.28 s | 3.96 s | 0.23 s | 7.6 ms | 524x | agree: max abs diff 7.3e-06 (tol 1e-03) |
| double-well * | the two lowest levels of a quantum double well | 6.15 s | 3.24 s | 0.23 s | 2.9 ms | 1120x | agree: max abs diff 9.2e-07 (tol 1e-04) |
| trefoil * | electrostatic energy of a charged trefoil knot in a box | 14 s | 7.63 s | 0.35 s | 0.12 s | 61x | agree: relative difference 1.4e-05 (tol 2e-02) |
| nurbs | a rational NURBS surface fitted to a calla lily: 126 control coordinates and 42 weights | 5.95 s | 3.63 s | 0.51 s | 0.27 s | 14x | agree: max abs diff 1.6e-05 (tol 1e-04) |
| magnet | 1,500 steps of a damped pendulum over three magnets, from 25,600 starting points | 3.87 s | 2.76 s | 1.31 s | 1.07 s | 2.6x | agree: max abs diff 3.0e-13 (tol 1e-06) |
| thinfilm | the colour of a soap film at 262,144 pixels, from its reflectance at 36 wavelengths | 2.58 s | 92 ms | 0.32 s | 69 ms | 1.3x | agree: max abs diff 1.2e-15 (tol 1e-09) |
| momentum | 500 steps of heavy-ball momentum on the Rosenbrock function | 0.75 s | 70 ms | 0.23 s | 0.89 ms | 79x | agree: max abs diff 6.9e-15 (tol 1e-12) |

\* the two sides use different methods or discretisations for the same
answer; the notes below say how.

## What the abstraction costs

- **A fixed cost of 1 to 2 seconds per program, cold.** On problems that take
  scipy a millisecond (ring, lqr, chirp, arbitrage, momentum) this is nearly
  all of SEL's time: parsing, tracing, compiling, and the checks.
- **Warm, SEL is slower on most problems:** the median warm ratio is 79x,
  and the median cold ratio 11x. Most references are specialised: a
  tridiagonal eigensolver (bell, double-well), a Riccati recursion (lqr),
  shooting in one dimension (blowup), two root-finds on reaction extents
  (reforming), or an explicit time-stepper (pendulum, maxwell). SEL states
  the problem, solves it with a general method, then checks the answer.
- **Where both sides use the same kind of method, the gap is smaller:**
  ct, video, denoise, swarm and the rectifier sit between 2.7x and 14x warm.
  Maxwell shows the other extreme: one spacetime least-squares solve over
  9,216 coefficients against a leapfrog stepper, about 1000x.
- **SEL is faster where the general method is the better method:**
  optimal transport (35x faster than numpy's Sinkhorn) and the Fano
  minimax (3x faster than 60 Nelder-Mead restarts).
- **Identical arithmetic is the purest measure of the overhead:** momentum
  (the same 500-step recurrence, 70 ms against 0.9 ms warm) and turing
  (the same explicit steps, 30x; its warm rows build the program again,
  because SEL keeps the values it has evaluated).
- **Where the work is dense matrix products, there is no gap:** flow, 500
  Runge-Kutta steps of 2-D Navier-Stokes, takes SEL 4.6 s warm and a numpy
  FFT solver 5.0 s. The two use different methods for the same flow.

## Where a fair timing is not possible

| example | why it is not timed |
|---|---|
| [allencahn](../allencahn) | no reference: the checks are symmetry, a refused saddle and the 1-D tanh wall |
| [bec](../bec) | the reference checks SEL's answer (re-measures or replays it) and solves nothing itself |
| [bilevel](../bilevel) | the reference minimises a closed-form ridge solution; the other two parts are closed forms |
| [catenoid](../catenoid) | the reference is a closed form or a published constant: it does no work comparable to a solve |
| [choreo](../choreo) | the reference checks SEL's answer (re-measures or replays it) and solves nothing itself (it integrates Newton's equations from SEL's orbit) |
| [codec](../codec) | the reference is a different method (PCA, JPEG) on the same image, not the same training problem |
| [color](../color) | the reference is a closed form or a published constant: it does no work comparable to a solve (a 4x4 linear solve, valid because the bounds are inactive) |
| [compiled](../compiled) | not an example: the generated JAX for programs.sel and learning.sel |
| [curves](../curves) | the reference is a closed form or a published constant: it does no work comparable to a solve |
| [dicom](../dicom) | the ct program on a real slice (needs pydicom); the ct row measures the same solver |
| [diffusion](../diffusion) | a trained model: the reference replays SEL's trained network in numpy; nothing independent is trained |
| [dualcontour](../dualcontour) | the reference checks SEL's answer (re-measures or replays it) and solves nothing itself |
| [elastica](../elastica) | the reference is a closed form or a published constant: it does no work comparable to a solve (elliptic integrals) |
| [geodesic](../geodesic) | the reference (solve_bvp) starts from SEL's own path, and lensing has several branches |
| [grpo](../grpo) | stochastic training with no reference |
| [h2plus](../h2plus) | the reference is a closed form or a published constant: it does no work comparable to a solve (Wind 1965) |
| [heavyfilm](../heavyfilm) | the reference solves a different formulation: the sag is given and the load found |
| [helium](../helium) | the reference is a closed form or a published constant: it does no work comparable to a solve (Pekeris) |
| [hello](../hello) | a language model with no reference |
| [hydrogen](../hydrogen) | the reference is a closed form or a published constant: it does no work comparable to a solve |
| [kan](../kan) | a trained model: the reference replays SEL's trained network in numpy; nothing independent is trained |
| [merton](../merton) | the reference is a closed form or a published constant: it does no work comparable to a solve; the Monte Carlo there evaluates a policy, it does not find one |
| [modern](../modern) | a trained model: the reference replays SEL's trained network in numpy; nothing independent is trained |
| [nls3d](../nls3d) | the reference (shooting) starts from SEL's own answer; seeded on its own it may land on another branch |
| [nosecone](../nosecone) | the reference is a closed form or a published constant: it does no work comparable to a solve (Newton's 1685 solution) |
| [orbitals](../orbitals) | the reference is a closed form or a published constant: it does no work comparable to a solve |
| [pll](../pll) | the reference checks SEL's answer (re-measures or replays it) and solves nothing itself (it re-runs the loop forward at SEL's settings) |
| [qbounce](../qbounce) | the reference is a closed form or a published constant: it does no work comparable to a solve (Airy zeros) |
| [raytrace](../raytrace) | the answer is the known scene that generated the image |
| [router](../router) | a trained model: the reference replays SEL's trained network in numpy; nothing independent is trained |
| [routes](../routes) | the reference discretises differently and starts from a class seed; one route lands in another class |
| [schwarz](../schwarz) | the reference checks SEL's answer (re-measures or replays it) and solves nothing itself (it triangulates SEL's field and compares with published values) |
| [slowrl](../slowrl) | a trained model: the reference replays SEL's trained network in numpy; nothing independent is trained |
| [stokes](../stokes) | the reference is a closed form or a published constant: it does no work comparable to a solve (a manufactured solution) |
| [stories](../stories) | a trained model: the reference replays SEL's trained network in numpy; nothing independent is trained; the data is downloaded |
| [teapot](../teapot) | the reference is a deliberately brute-force march on 1,500 of the 172,800 rays: a check, not a rival |
| [transformer](../transformer) | has its own benchmark against a hand-written JAX twin: transformer/tax.py |
| [tunneling](../tunneling) | the reference is a 40-digit mpmath table: not comparable arithmetic |
| [vortex](../vortex) | the reference is a closed form or a published constant: it does no work comparable to a solve (Burgers-Rott) |
| [wells](../wells) | the reference scans a grid for every minimum; SEL makes one local solve per start |
| [wiener](../wiener) | the reference is a closed form or a published constant: it does no work comparable to a solve (Merton, Black-Scholes) |
| [xray](../xray) | the answer is the known spectrum the data came from |
| [zoo](../zoo) | the reference L-BFGS-B is given no gradient, so it differentiates by finite differences: unfair to it |

## Notes on each case

- **ring**: both are dense eigensolvers on the same matrix; the problem is tiny, so this row measures SEL's fixed cost almost alone.
- **lqr**: SEL minimises the whole trajectory; the reference runs the Riccati recursion, an O(H) specialised algorithm: microseconds, so this is SEL's fixed cost.
- **chirp**: same start, same model; scipy least_squares (trust-region, tolerances 1e-15).
- **arbitrage**: SEL's trade selection against scipy linprog (HiGHS); both solve the same LP.
- **bell**: SEL runs three constrained minimisations over a Chebyshev basis; the reference is one tridiagonal eigensolve on a 4000-point grid. Different methods for the same numbers, and LAPACK's is the natural one.
- **blowup**: SEL solves the whole profile at once; the reference shoots with RK45 and a root finder, which suits 1-D problems best.
- **overdrive**: SEL solves for the periodic orbit directly; the reference marches 8 cycles of RK45 (rtol 1e-10) to reach it. Different routes; agreement is 1e-3.
- **frontier**: the same 12 QPs; scipy SLSQP (ftol 1e-12) one at a time from an equal mix.
- **reforming**: SEL minimises Gibbs energy; the reference solves the two reaction extents with nested brentq on equilibrium constants, a method that only works with few reactions.
- **skyrmion**: SEL minimises the energy over a Chebyshev profile; the reference is scipy solve_bvp (tol 1e-8) plus a 400k-point quadrature.
- **swarm**: the example's small instance, the one SLSQP can do; the 24-agent flagship has no reference.
- **transport**: SEL's plan selection against log-domain Sinkhorn in numpy (tol 1e-12); stopping rules differ, and the problem is memory-bound, so a GPU helps SEL most here.
- **turing**: identical arithmetic (explicit Euler, sparse Laplacian); SEL runs it as a scan. The cleanest measure of what the abstraction costs. SEL keeps evaluated values, so each WARM repetition builds the program again and pays its tracing.
- **flow**: the same flow, time step and Runge-Kutta scheme by two methods: SEL multiplies by a 171-mode cosine and sine basis and keeps all 500 steps; numpy uses FFTs and the flux form and keeps one. The example's own test at t = 5 (1e-3, of time-step error); its full run is 4,000 steps. SEL keeps evaluated values, so each WARM repetition builds the program again and pays its tracing.
- **video**: the same quadratic; scipy conjugate gradients (rtol 1e-9).
- **schmitt**: SEL fits each waveform as a whole function (the trigger staged from the plain one); the reference integrates both with RK45 (rtol 1e-10). Agreement is 0.05 V.
- **denoise**: the same objective; scipy L-BFGS-B with a hand-written numpy gradient (ftol 1e-13).
- **ct**: the same two objectives; sparse direct solve and L-BFGS-B (ftol 1e-15). Both sides build their own projection matrix, inside the timing.
- **soapfilm**: SEL minimises area over a spectral basis; the reference minimises finite-difference area (JAX gradient, scipy L-BFGS-B). Different discretisations, agreeing to 2e-3 in area; the reference uses JAX too, so it runs where SEL does.
- **paths-lp**: the same LP (1024 unknowns, ~4k rows); scipy linprog (HiGHS).
- **paths-bellman**: SEL's Bellman recursion against Dijkstra with a heap: an asymptotically better algorithm, which is the point of showing it. As for turing, each WARM repetition builds the program again.
- **rectifier**: SEL fits the whole trajectory at once; the reference integrates the stiff ODE with Radau (rtol 1e-10). Different routes; the example holds them to 5e-3 V.
- **fano**: SEL solves the minimax once; the reference restarts Nelder-Mead 60 times, because one start does not reliably find it. Its time is for all 60.
- **aufbau**: SEL minimises energy for each level over a spectral basis; the reference is a tridiagonal eigensolve on 12,000 points with Richardson extrapolation.
- **maxwell**: SEL solves one spacetime least-squares problem over 9,216 Chebyshev coefficients; the reference is Yee FDTD on 240x240. Different discretisations, held to 2% (relative L2).
- **tsp**: a heuristic against a heuristic: SEL anneals an elastic net (25 warm-started solves); the reference is 2-opt with 20 restarts in pure Python. The example holds the tours within 1% of each other.
- **pendulum**: SEL fits the whole motion as a function; the reference steps it with RK45 (rtol 1e-10). The reference is inline in run.py.
- **double-well**: two constrained minimisations against one tridiagonal eigensolve on 4,000 points, the natural method in 1-D. The reference is inline in run.py.
- **trefoil**: SEL minimises the variational energy; the reference is a fast sine-transform Poisson solver on 64^3. Different discretisations, held to 2%.
- **nurbs**: one nonconvex fit from the same start. SEL runs L-BFGS on its own derivative and then Newton steps that certify the minimum; the reference is scipy's L-BFGS-B with a gradient written by hand, and certifies nothing.
- **magnet**: identical arithmetic: SEL's four recurrences against the same semi-implicit Euler loop in numpy. SEL keeps every step of the trajectory and runs it once for each of the two outputs read; the loop keeps the current state.
- **thinfilm**: identical formulas, no solve on either side: SEL's definitions against the same array arithmetic in numpy.
- **momentum**: identical arithmetic: SEL's optimiser rule against the same recurrence in a numpy loop. Two unknowns, so this is SEL's fixed cost.
