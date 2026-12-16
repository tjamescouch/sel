# A rotating condensate, and the lattice it invents

Spin a Bose-Einstein condensate fast enough and it cannot stay smooth: the
rotating-frame Gross-Pitaevskii energy is lowered by nucleating quantised
vortices -- isolated zeros of $|\psi|^2$ around which the phase winds by
exactly $2\pi$ -- and the vortices arrange themselves into a lattice.
Nothing in the objective names a vortex or a position; the topology is
spontaneous. `bec.sel` states the functional over a complex order parameter
$\psi = u + iv$ as two coupled function unknowns with a continuum norm
constraint, and lbfgs does the rest in about ten seconds.

```
python examples/bec/run.py            # ~15 s; writes bec.png
```

<img src="bec.png" width="900" alt="Condensate density with eight vortex cores, superfluid current streamlines circulating around each, and the phase field's 2-pi pinwheels">

```sel
bec = @[u: (R, R) -> R, v: (R, R) -> R]
  int[x: -3.5..3.5, y: -3.5..3.5] (
    0.5 * (dx(u)(x, y)^2 + dy(u)(x, y)^2 + dx(v)(x, y)^2 + dy(v)(x, y)^2)
    + 0.5 * (x^2 + y^2) * (u(x, y)^2 + v(x, y)^2)
    + 0.5 * g * (u(x, y)^2 + v(x, y)^2)^2
    - omega * (u(x, y) * (x * dy(v)(x, y) - y * dx(v)(x, y))
               - v(x, y) * (x * dy(u)(x, y) - y * dx(u)(x, y)))
  )
  st int[x: -3.5..3.5, y: -3.5..3.5] (u(x, y)^2 + v(x, y)^2) = 1
```

Everything the captions claim is re-measured outside the solver:

* **The constraint**, by trapezoid rule on a 241x241 grid: $\int |\psi|^2 =$
  1.000000, with the witness reporting violation 2.5e-10.
* **The energy**, recomputed from the sampled fields with finite differences
  and trapezoid rule -- none of SEL's spectral machinery -- agrees with the
  reported objective (2.4295) to 7.5e-4.
* **The topology**: eight deep zeros of $|\psi|^2$ (density below 2e-5
  against a peak near 0.1), and around every one the circulation integral
  $\frac{1}{2\pi}\oint \nabla\arg\psi \cdot d\mathbf{l}$ comes out $+1.0000$
  -- quantised, and all co-rotating with $\Omega$, as physics demands.

The seed matters and is honest about it: $u = v = 0$ is a stationary saddle
and a rotationally symmetric start has no way to choose vortex positions, so
`run.py` starts from a slightly asymmetric Gaussian blob. The *number* eight
and the lattice geometry are then the minimiser's own choice at
$\Omega = 0.88$, $g = 80$.
