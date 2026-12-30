# 2D Navier-Stokes: two shear layers roll up, pair and merge

Incompressible flow on the periodic box [0, 2π]², written for the vorticity ω.
The stream function ψ makes the velocity divergence-free by construction, so
there is no pressure to solve for:

```math
\omega_t + u\,\omega_x + v\,\omega_y = \nu\,\nabla^2\omega,\qquad
-\nabla^2\psi = \omega,\qquad u = \psi_y,\quad v = -\psi_x
```

```
adv(w) = Qt ((Q (w * S) Dt) * (D w Qt) - (D (w * S) Qt) * (Q w Dt)) Q
step(w, g) = g * g * w + (dt / 6) (g * g * k1 + 2 g * (k2 + k3) + k4)
  where k1 = adv(w)
        k2 = adv(g * (w + (dt / 2) k1))
        k3 = adv(g * w + (dt / 2) k2)
        k4 = adv(g * g * w + dt (g * k3))

W[t: 0..T] = step(W[t-1], g0)
W[0] = Qt w0 Q
```

```
python examples/files/flow/run.py          # about 4 minutes and 7 GB; writes flow.png
```

<img src="flow.png" width="900" alt="Vorticity of two shear layers at five moments: flat layers, roll-up into four vortices each, pairing, merging, and one vortex of each sign left">

The first 16 time units, moving: [flow.gif](flow.gif).

<img src="flow.gif" width="320" alt="The vorticity from t = 0 to t = 16: the layers roll up, the vortices pair and merge">

* **Space.** `W[t]` holds the coefficients of ω in real Fourier modes,
  `w = Q W Qt`: index 0 is the constant, 1..m are cosines and m+1..2m are
  sines. The columns of `Q` are orthonormal and those of `D` are their
  derivatives, so every derivative is a matrix product and the Poisson solve
  is an elementwise product with `S = 1 / (ka² + kb²)`. Rows are y and
  columns are x.
* **Aliasing.** A product of two modes reaches wavenumber 2m. On n points it
  folds back to n − 2m, which misses the kept modes when n − 2m > m. So
  `m < n/3`: 85 for 256.
* **Time.** With g = exp(−ν(ka² + kb²)dt/2), viscosity is applied exactly and
  Runge-Kutta 4 handles only the advection N:

```math
\begin{aligned}
k_1 &= N(W), & k_2 &= N\!\left(g\,(W + \tfrac{dt}{2}k_1)\right),\\
k_3 &= N\!\left(gW + \tfrac{dt}{2}k_2\right), & k_4 &= N\!\left(g^2W + dt\,g\,k_3\right),\\
W' &= g^2W + \tfrac{dt}{6}\left(g^2k_1 + 2g(k_2+k_3) + k_4\right)
\end{aligned}
```

* **Start.** Two shear layers of opposite sign, each a sech² of width
  d = 0.12, plus four small waves in x that decide where the vortices form.
* **The inverse problem.** `fit` is given the flow at two steps, 50 apart,
  and finds the viscosity that takes one to the other. SEL differentiates
  through the 50 steps:

```math
\begin{aligned}
\mathrm{fit}&=\arg\min_{z\ge0}\ \sum_a\sum_b\big(X_{L,a,b}-W_{T_0+L,a,b}\big)^2 \\
X_t&=\mathrm{step}\big(X_{t-1},\,G(z)\big),\quad t=0,\dots,L,\qquad X_0=W_{T_0}
\end{aligned}
```

```
fit = @[z: R >= 0] +[a] +[b] (X[L, a, b] - W[T0 + L, a, b])^2
  where X[t: 0..L] = step(X[t-1], G(z))
        X[0] = W[T0]
fit via lbfgs start z: 0.01
```

## The checks

`reference.py` is a second solver by a different method: FFTs, the flux form
div(uω), and plain RK4 with viscosity inside the step. `run.py` compares the
two and asserts the rest. What it prints, without the witness of `fit`:

```text
4000 steps, coefficients (171, 171): 40 s
basis: |Q'Q - I|                                1.47e-14   (limit 1e-12)
resolution: |mode m-5..m| / largest             2.81e-05   (limit 0.001)
energy lost against 2 nu int Z dt               1.89e-06   (limit 1e-05)
against FFT at t = 5                            3.24e-04   (limit 0.001)
against FFT at t = 10                           8.44e-05   (limit 0.001)
against FFT at t = 20                           7.94e-05   (limit 0.001)
viscosity from two snapshots (70 s)             8.33e-15   (limit 1e-08)
time step: dt / 1 at t = 5                      2.79e-03   (limit 0.005)
time step: dt / 2 at t = 5                      1.71e-04   (limit 0.0003)
time step: dt / 4 at t = 5                      1.09e-05   (limit 3e-05)
```

* **Energy.** Advection moves energy but neither makes nor destroys it, so
  with E = ½∫|u|² and Z = ½∫ω², dE/dt = −2νZ. The energy lost over the run
  matches 2ν∫Z dt to 2 parts in a million.
* **The 0.3% at t = 5 is time-step error.** The last three lines compare
  against the FFT solver at dt/8. Each halving of dt cuts the error about 16
  times, as a fourth-order method should: about 1 part in 100,000 at dt/4.
  At the same dt the two solvers agree more closely than either is accurate,
  because both use fourth-order Runge-Kutta and make similar errors.
* **The solvers are compared up to t = 20.** After that, only the energy
  balance and the resolution check apply.
* **The recovered viscosity is an identical-twin test:** clean data from the
  same solver. It shows the gradients are right. It says nothing about noisy
  measurements.
* **Memory.** The recurrence keeps every step: 0.94 GB of coefficients here.
