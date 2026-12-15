# The SEL example gallery

Every example is a small SEL program, a `run.py` that solves it and checks it
against an independent reference (numpy, scipy, closed forms, RK45, finite
differences, a DST spectral solve), and at most one picture, drawn from the
solved program. Click through for the program and the story.

```
python examples/make_images.py        # regenerate every picture and verify each one landed (~5 min)
```

<table>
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
