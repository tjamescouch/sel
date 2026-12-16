# The SEL example gallery

Every example is a small SEL program, a `run.py` that solves it and checks it
against an independent reference (numpy, scipy, closed forms, RK45, finite
differences, a DST spectral solve), and at most one picture, drawn from the
solved program. Click through for the program and the story.

A folder holds `<name>.sel` (the program), `run.py` (`setup` / `solve` /
`check` / `draw`, with `--no-plot` to skip the picture), `reference.py` where
the independent implementation is big enough to name (imported by both
`run.py` and the example's test, so there is exactly one copy of it),
`README.md`, and the picture.

```
python examples/make_images.py        # regenerate every picture and verify each one landed (~5 min)
```

<table>
<tr>
<td align="center" colspan="2">
  <a href="stories/"><img src="stories/stories.png" width="860" alt="Held-out loss falling past the n-gram yardsticks, and the same story prompt continued at each checkpoint"></a><br>
  <b><a href="stories/">stories</a></b> — a transformer learns English in minutes: 1.4M parameters on TinyStories, attention as the softmin binder, trained as one argmin;<br>the solved model equals an independent numpy forward pass to 1e-12 and beats every n-gram yardstick
  </p><p align="center">
  <a href="frontier/"><img src="frontier/frontier.png" width="860" alt="The efficient frontier, long-only frontier, capital market line and tangency portfolio, with the long-only transition map"></a><br>
  <b><a href="frontier/">frontier</a></b> — Markowitz portfolio selection as a family of constrained argmins, the frontier traced by one sweep over target returns;<br>every portfolio matches its closed form (KKT system, two-fund theorem, tangency = S<sup>-1</sup>(&mu; - rf)) and the long-only mandate matches scipy
  </p><p align="center">
  <a href="curves/"><img src="curves/curves.png" width="860" alt="Catenary against a cosh, the Fermat ray pinned to the road, and the brachistochrone against the cycloid"></a><br>
  <b><a href="curves/">curves</a></b> — three variational classics, each one argmin over a function unknown: the hanging chain matches the catenary to 1e-8,<br>the Fermat ray rides the road where the index gradient says to, and the bead rides the cycloid that dips below its destination
  </p><p align="center">
  <a href="wiener/"><img src="wiener/wiener.png" width="860" alt="GBM candles and paths, the learned hedge against Black-Scholes delta, the hedged P&L collapse, and the Kelly point"></a><br>
  <b><a href="wiener/">wiener</a></b> — selections under a Wiener process: the Kelly bet lands on Merton's closed form, and a variance-optimal<br>hedge rediscovers the Black–Scholes price and delta from sampled paths alone, collapsing the book's out-of-sample risk sevenfold
  </p><p align="center">
  <a href="denoise/"><img src="denoise/denoise.png" width="860" alt="Five variational denoisers on one phantom: Tikhonov blurs, Laplacian rings, TV staircases, Huber-TV smooths, L1-TV shrugs off impulses"></a><br>
  <b><a href="denoise/">denoise</a></b> — the denoising family, one line apart: the quadratic two match exact DCT closed forms,<br>the nonlinear three match scipy, and L1 fidelity is immune to the impulse spikes that pockmark every L2 method
  </p><p align="center">
  <a href="vortex/"><img src="vortex/vortex.png" width="860" alt="Three 3D Navier-Stokes Burgers-Rott vortex regimes: inward-spiraling, axially-stretching streamlines, teal to orange with core speed"></a><br>
  <b><a href="vortex/">vortex</a></b> — the 3D Navier–Stokes Burgers–Rott vortex family at three viscosities: each circulation profile<br>matches the exact closed form, and lowering viscosity concentrates the swirl into a tighter, faster orange core
  </p><p align="center">
  <a href="merton/"><img src="merton/merton.png" width="860" alt="Merton's problem three ways: wealth fan under the learned policy, allocation and consumption against the closed form, and the value function"></a><br>
  <b><a href="merton/">merton</a></b> — one stochastic control problem solved in path space, by the HJB equation, and in closed form:<br>the verification theorem says the three must agree, and they do, each route checking the others
  </p><p align="center">
  <a href="blowup/"><img src="blowup/blowup.png" width="860" alt="Three discrete self-similar blow-up modes and eigenvalues, the finite-time collapse, and the space-time singularity cone"></a><br>
  <b><a href="blowup/">blowup</a></b> — finite-time blow-up of u_t = u_xx + u³: profile and quantized eigenvalue solved jointly, constraints<br>picking each mode off the discrete ladder, every mode checked against RK45 shooting (the bell to 7e-13)
</p>

<p align="center">
  <a href="nls3d/"><img src="nls3d/nls3d.png" width="860" alt="Three branches of the 3D NLS self-similar collapse profile with their nonlinear eigenvalues, and the physical-space wave collapse"></a><br>
  <b><a href="nls3d/">nls3d</a></b> — 3D supercritical NLS collapse: complex profile Q(y) and both nonlinear eigenvalues (A, b) in one<br>selection, three branches from three starts, each confirmed by independent RK45 shooting (to 2.8e-8)
</p>

<p align="center">
  <a href="ct/"><img src="ct/ct.png" width="700" alt="Phantom, sinogram, and four CT reconstructions: backprojection, FBP, ridge, and nonnegative TV"></a><br>
  <b><a href="ct/">ct</a></b> — computed tomography: Beer-Lambert, the Radon transform, filtered backprojection and the argmin that<br>replaces it; every route matches an independent NumPy/SciPy reference, and nonnegative TV halves the RMSE
</p>

<p align="center">
  <a href="modern/"><img src="modern/modern.png" width="700" alt="Per-head held-out attention with one head locked on j = i-2, and the held-out loss between the bigram bound and the order-2 oracle"></a><br>
  <b><a href="modern/">modern</a></b> — a modern Transformer block: tied embeddings, RoPE, grouped-query attention; a numpy forward<br>pass agrees to 1e-15, the rotary scores come out Toeplitz, and one head locks onto exactly j = i−2
</p>
</td>
</tr>
<tr>
<td align="center" colspan="2">
  <a href="orbitals/"><img src="orbitals/orbitals.png" width="860" alt="The 1s, 2p and 3d electron clouds of an artificial atom"></a><br>
  <b><a href="orbitals/">orbitals</a></b> — the s, p and d shells of an artificial atom (a quantum dot), each a selection over a function of three variables;<br>the clouds are draws from each solved orbital's own |ψ|², and the energies match the closed forms to ~2e-5
</td>
</tr>
<tr>
<td align="center" colspan="2">
  <a href="schrodinger/"><img src="schrodinger/schrodinger.png" width="860" alt="Schrödinger eigenstates in a harmonic and a double well"></a><br>
  <b><a href="schrodinger/">schrodinger</a></b> — eigenstates as selections: argmin ⟨ψ|H|ψ⟩ st ‖ψ‖ = 1, excited states by one more (orthogonality) constraint;<br>harmonic well exact to 4e-12, double-well tunnelling pair matching an independent eigensolver
</td>
</tr>
<tr>
<td align="center" colspan="2">
  <a href="maxwell/"><img src="maxwell/maxwell.png" width="820" alt="The light cone of a radiating dipole, and its E and B fields"></a><br>
  <b><a href="maxwell/">maxwell</a></b> — Maxwell's equations in tensor form, solved for the field-strength tensor F of a radiating dipole<br>as one spacetime least-squares selection; the light cone is found, not imposed, and an independent FDTD solve is 1e-3 away
</td>
</tr>
<tr>
<td align="center" colspan="2">
  <a href="geodesic/"><img src="geodesic/geodesic.png" width="820" alt="Geodesics lensed around a hill, and hyperbolic geodesics on their exact circles"></a><br>
  <b><a href="geodesic/">geodesic</a></b> — the metric tensor is the program: a fan of 24 geodesics as one selection, lensed around a hill<br>(each on scipy's geodesic-ODE solve to 3e-5); swap one line and the same fan does hyperbolic geometry, matching the closed forms
</td>
</tr>
<tr>
<td align="center" colspan="2">
  <a href="turing/"><img src="turing/turing.png" width="760" alt="Gray-Scott Turing patterns forming over time in three regimes"></a><br>
  <b><a href="turing/">turing</a></b> — Gray–Scott reaction–diffusion: two coupled recurrences, 3,500 steps as one scan, three feed/kill rates;<br>the scan matches a numpy loop to 4e-15, and the rates are recovered to ten digits by differentiating <i>through</i> the rollout
</td>
</tr>
<tr>
<td align="center" colspan="2">
  <a href="transport/"><img src="transport/transport.png" width="860" alt="Displacement interpolation carrying @ into lambda"></a><br>
  <b><a href="transport/">transport</a></b> — entropic optimal transport by its concave dual, the plan carrying the language's "@" into its "λ";<br>4,000 duals against a 3.96-million-entry kernel in ~2 s, matching a log-domain Sinkhorn fixed point entrywise
</td>
</tr>
<tr>
<td align="center" colspan="2">
  <a href="swarm/"><img src="swarm/swarm.png" width="760" alt="The swarm crossing: a vortex of 24 collision-constrained trajectories"></a><br>
  <b><a href="swarm/">swarm</a></b> — 24 agents crossing a ring under 15,732 pairwise separation constraints: the crossing becomes a vortex,<br>the closest pair rides exactly on dmin, and scipy's SLSQP lands on the same objective to nine digits (on a small instance of the same program)
</td>
</tr>
<tr>
<td align="center" width="50%">
  <a href="trefoil/"><img src="trefoil/trefoil.png" width="420" alt="The charged trefoil"></a><br>
  <b><a href="trefoil/">trefoil</a></b> — the potential of a charged knot:<br>3-D Poisson as an energy argmin, checked by DST
</td>
<td align="center" width="50%">
  <a href="stokes/"><img src="stokes/stokes.png" width="420" alt="Stokes flow"></a><br>
  <b><a href="stokes/">stokes</a></b> — least dissipation <code>st div(u) = 0</code>:<br>a constraint on a continuum, exact to 2e-9
</td>
</tr>
<tr>
<td align="center">
  <a href="soapfilm/"><img src="soapfilm/soapfilm.png" width="420" alt="The soap film"></a><br>
  <b><a href="soapfilm/">soapfilm</a></b> — the minimal surface in three lines
</td>
<td align="center">
  <a href="pendulum/"><img src="pendulum/pendulum.png" width="420" alt="Pendulum phase portrait"></a><br>
  <b><a href="pendulum/">pendulum</a></b> — an ODE as an argmin, RK45 dots on every curve
</td>
</tr>
<tr>
<td align="center">
  <a href="optimizers/"><img src="optimizers/optimizers.png" width="420" alt="Step rules on the Rosenbrock valley"></a><br>
  <b><a href="optimizers/">optimizers</a></b> — optimizers written in SEL (<code>via rule(step)</code>),<br>raced down the Rosenbrock valley
</td>
<td align="center">
  <a href="zoo/"><img src="zoo/zoo.png" width="420" alt="The post-training zoo frontier"></a><br>
  <b><a href="zoo/">zoo</a></b> — nine post-training methods on one reward-vs-KL frontier
</td>
</tr>
<tr>
<td align="center">
  <a href="grpo/"><img src="grpo/grpo.png" width="420" alt="GRPO learning curves and final policy"></a><br>
  <b><a href="grpo/">grpo</a></b> — GRPO in 25 lines; the sparse-reward story in one heatmap
</td>
<td align="center">
  <a href="transformer/"><img src="transformer/transformer.png" width="420" alt="The trained attention map"></a><br>
  <b><a href="transformer/">transformer</a></b> — a causal LM in 30 lines; attention finds the one position that matters
</td>
</tr>
<tr>
<td align="center">
  <a href="hello/"><img src="hello/hello.png" width="420" alt="The bigram transition matrix"></a><br>
  <b><a href="hello/">hello</a></b> — the first program: a bigram of Shakespeare, and what it learned
</td>
<td align="center">
  <a href="bilevel/"><img src="bilevel/bilevel.png" width="420" alt="Hyperparameter tuned through an inner solve"></a><br>
  <b><a href="bilevel/">bilevel</a></b> — differentiating <i>through</i> a solver; closed forms throughout
</td>
</tr>
</table>

## Not pictured

* [`programs.sel`](programs.sel), [`learning.sel`](learning.sel) — the core
  battery: least squares, ridge + tuning, SVM, k-means, an oscillator BVP,
  MLP classification, attention, games, MPC, and more; run them with
  [`run_examples.py`](run_examples.py), checked in `tests/test_runtime.py`.
* [`rosetta.sel`](rosetta.sel) — one of each surface form, for the printer
  round-trip.
* [`compiled/`](compiled/) — the standalone JAX that `sel compile` emits for
  the battery, kept readable on purpose.
