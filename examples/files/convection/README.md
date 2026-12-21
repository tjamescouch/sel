# When a heated layer starts to move, and the heat it then carries

A layer of fluid is heated from below. While the Rayleigh number Ra is small
it stays still and only conducts. Past a critical value it turns over in
rolls. Two programs: one finds that value, the other finds the rolls.

**Onset.** Of all disturbances of wavenumber a with unit dissipation, find
the one that gains most from buoyancy. The most it can gain is 1/√Ra(a):

```math
\frac{1}{\sqrt{Ra(a)}}=\max_{w,\theta}\ \int_0^1 2\,w\,\theta\,dz\quad\text{s.t.}\quad\int_0^1\Big(\tfrac{w''^2}{a^2}+2w'^2+a^2w^2+\theta'^2+a^2\theta^2\Big)dz=1
```

```sel
rigid = @[p1: R -> R, q1: R -> R] -gain(wall(p1), slip(q1)) st loss(wall(p1), slip(q1)) = 1
rigid via eigen disc p1: cheb(16), q1: cheb(16) quad 40
```

Both sides are quadratic, so `via eigen` returns the global optimum. A solid
plate needs w = w′ = 0, which `wall(p) = z²(1−z)²p` builds in. A free
surface needs only w = 0: zero stress is the natural condition of the
integral, so nothing has to be imposed.

**Rolls.** The steady Boussinesq equations between solid plates, for the
stream function ψ and the temperature 1 − z + θ:

```math
\tfrac{1}{Pr}(u\,\omega_x+w\,\omega_z)=\nabla^2\omega+Ra\,\theta_x,\qquad u\,\theta_x+w\,\theta_z-w=\nabla^2\theta
```

```sel
miss(A, B) = ||spin(A, B)||^2 / Ra^2 + ||heat(A, B)||^2
roll = @[X: [M+1, N], Y: [M+1, N]] miss(X * da, Y * db) + ||X[0]||^2
roll via newton(100) start X: A0, Y: B0
```

ψ is a sine series and θ a cosine series along the layer, both Chebyshev
across it. The unknowns minimise the squared residual of both equations at
collocation points. Each mode is measured in units of its own diffusion
(`da`, `db`), so every unknown is of size one; on the raw coefficients
Newton stalls.

```
python examples/files/convection/run.py          # about four minutes; writes convection.png
```

<img src="convection.png" width="860" alt="Top left: three curves of Rayleigh number against wavenumber, one for each pair of boundaries, with minima marked at 1707.8, 1100.6 and 657.5. Top right: the Nusselt number stays at 1 up to Ra 1708 and then rises to 2.65 at Ra 10,000, passing through four published points. Bottom: temperature and streamlines of a pair of counter-rotating rolls at Ra 2,000 and at Ra 10,000, where the hot and cold plumes are much sharper.">

| boundaries | critical wavenumber | critical Ra | textbook |
|---|---|---|---|
| two solid plates | 3.1164 | 1707.7618 | 1707.762 |
| one solid, one free | 2.6824 | 1100.6496 | 1100.650 |
| two free surfaces | 2.2215 | 657.5114 | 27π⁴/4 = 657.5114 |

| Ra | Nu | 1 + ⟨wθ⟩ | published | residual |
|---|---|---|---|---|
| 2,000 | 1.2105 | 1.2105 | 1.2105 | 2.5e-11 |
| 3,000 | 1.6602 | 1.6602 | 1.6602 | 1.9e-08 |
| 5,000 | 2.1103 | 2.1103 | 2.1103 | 2.1e-05 |
| 10,000 | 2.6524 | 2.6524 | 2.6525 | 2.1e-03 |

Rolls at Prandtl number 0.71 and wavenumber 3.117. Nu is the heat carried
divided by conduction alone.

**What is checked.**

- **Onset, by another method.** `reference.py` solves the same stability
  problem as a two-field Chebyshev collocation eigenproblem. sel's nine
  points on each curve agree with it to 1e-6, and the two-free-surface curve
  with the closed form (π² + a²)³/a².
- **Onset, against the textbook.** The minimum of each curve, from a parabola
  through five solves, is within 2e-3 of Chandrasekhar's values.
- **Rolls, by an identity.** For a true steady flow the temperature gradient
  at the wall equals 1 + ⟨wθ⟩, the heat the motion carries. `reference.py`
  computes the second by Gauss quadrature; the two agree to 2e-4.
- **Rolls, against published values.** Nu is within 1e-4 of the finite-element
  table of McCurdy (arXiv 2610.31364), and 0.1 to 0.3% below Clever and Busse
  (1974). Both columns are as quoted in the report that contributed this
  example; the papers themselves were not read for it.

**What to know before trusting it.**

- **No flow is also a solution.** A fluid at rest satisfies both equations
  exactly at every Ra, and Newton can land there: the witness then says
  converged, with a residual near 1e-30 and Nu = 1. Which start finds the
  roll differs between JAX versions, with no pattern: at Ra = 2,000 a
  starting roll of size 100 finds the roll under JAX 0.10.2 and the fluid at
  rest under 0.12.2, and at Ra = 10,000 size 50 does the opposite. `run.py`
  therefore accepts an answer only if it carries heat. It tries the
  neighbouring roll first, then the program's own guess at four sizes, and
  fails loudly if none works.
- **Converged is not solved.** At Ra = 10,000 the witness says converged with
  a residual of 2.1e-3: a minimum of the residual at this resolution, not a
  root. Raise `M`, `N`, `J` and `I` together before going higher.
- **The rolls are steady solutions.** Nothing here tests whether they are stable.

This example was contributed as a bug report: the two programs, the checks
and the published values come from it.
