# Schrödinger as a selection

A quantum eigenstate is not an equation to SEL — it is a choice. The ground
state minimises the energy over normalised wavefunctions, and that is the
whole program:

```math
\min_{u_0}\ \int_{-6}^{6}\Big(\tfrac12\,u_0'(x)^2 + \tfrac12 x^2\,u_0(x)^2\Big)\,dx\quad\text{s.t.}\quad \int_{-6}^{6} u_0^2 = 1
```

```
h0 = @[u0: R -> R]
  int[x: -6..6] (0.5 dpsi(u0)(x)^2 + Vh(x) u0(x)^2)
  st int[x: -6..6] u0(x)^2 = 1
h0 via newton disc u0: cheb(48)
```

Each excited state minimises the same energy **orthogonally to the states
below it** — deflation is just one more constraint
(`st int u1(x) u0(x) = 0`), and the previous state is available by name
because `run()` publishes what it solves. The witness objective *is* the
energy eigenvalue.

```
python examples/files/schrodinger/run.py          # about 10 s; writes schrodinger.png
```

<img src="schrodinger.png" width="920" alt="Left: the harmonic oscillator's three lowest states drawn at their energy levels. Right: the double well's symmetric/antisymmetric pair, split only by tunnelling">

The grey region is classically forbidden (E < V): every tail you see
reaching into it is tunnelling. In the double well that tunnelling is the
whole story — the two lowest states are the symmetric and antisymmetric
combinations of left and right, degenerate but for the barrier, and their
splitting E1 − E0 = 0.0478 is the tunnelling rate.

* **Checks.** The harmonic energies match `E_n = n + 1/2` to ~4e-12 and the
  states match the Hermite-Gaussians to ~1e-7; the double-well pair matches
  an independent 4,000-point finite-difference eigensolver to 1e-6.
* **The zero function is a saddle** of every one of these problems (energy
  and constraints both have zero gradient there), so each solve gets an
  explicit start — `run(name, start={...})` with a crude sketch of the
  state, in the same Chebyshev basis the unknown uses.
