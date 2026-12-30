# A rotating condensate, and the lattice the seed places

Spin a Bose-Einstein condensate fast enough and it cannot stay smooth: the
rotating-frame Gross-Pitaevskii energy is lowered by quantised vortices --
isolated zeros of $|\psi|^2$ around which the phase winds by exactly
$2\pi$ -- arranged into a lattice. The seed places them, and the program
carries its own: over the 7th roots of unity the ring product telescopes,
$\prod_k (z - R\omega^k) = z^7 - R^7$, so one central winding plus a ring
of seven is the polynomial $z^8 - R^7 z$ under a Gaussian envelope --
plain arithmetic in `bec.sel`, and the minimiser relaxes that layout to
its energy minimum. The count is the seed's choice, not the
objective's -- other seeds converge to nine cores at a slightly higher
energy -- but the state itself holds up: an independent Fourier solve from
ten layouts found nothing below this seven-around-one (F46).
`bec.sel` states the functional over a complex order parameter
$\psi = u + iv$ as two coupled function unknowns with a continuum norm
constraint, and lbfgs (with restarts; see below) does the rest.

```math
\min_{\psi=u+iv}\ \int_{[-6,6]^2}\Big(\tfrac12|\nabla\psi|^2+\tfrac12 r^2|\psi|^2+\tfrac{g}{2}|\psi|^4-\Omega\,\mathrm{Re}\,\psi^{*}L_z\psi\Big)\,dA\quad\text{s.t.}\quad\int|\psi|^2=1,\qquad L_z=-i(x\,\partial_y-y\,\partial_x)
```

```
python examples/files/bec/run.py            # ~3 min; writes bec.png
```

<img src="bec.png" width="900" alt="Condensate density with eight vortex cores, superfluid current streamlines circulating around each, and the phase field's 2-pi pinwheels">

```math
\begin{aligned}
\mathrm{bec}=\arg\min_{u,\,v}\ &\int_{-6}^{6}\!\int_{-6}^{6}\Big(\tfrac12\big(u_x^2+u_y^2+v_x^2+v_y^2\big)+\tfrac12(x^2+y^2)(u^2+v^2)+\tfrac12\,g\,(u^2+v^2)^2 \\
&\qquad\qquad-\omega\big(u\,(x\,v_y-y\,v_x)-v\,(x\,u_y-y\,u_x)\big)\Big)\,dx\,dy \\
\text{s.t.}\quad&\int_{-6}^{6}\!\int_{-6}^{6}(u^2+v^2)\,dx\,dy=1
\end{aligned}
```

```sel
bec = @[u: (R, R) -> R, v: (R, R) -> R]
  int[x: -6..6, y: -6..6] (
    0.5 * (dx(u)(x, y)^2 + dy(u)(x, y)^2 + dx(v)(x, y)^2 + dy(v)(x, y)^2)
    + 0.5 * (x^2 + y^2) * (u(x, y)^2 + v(x, y)^2)
    + 0.5 * g * (u(x, y)^2 + v(x, y)^2)^2
    - omega * (u(x, y) * (x * dy(v)(x, y) - y * dx(v)(x, y))
               - v(x, y) * (x * dy(u)(x, y) - y * dx(u)(x, y)))
  )
  st int[x: -6..6, y: -6..6] (u(x, y)^2 + v(x, y)^2) = 1
```

Everything the captions claim is re-measured outside the solver:

* **The constraint**, by trapezoid rule on a 241x241 grid: $\int |\psi|^2 =$
  1.000000, with the witness reporting violation ~1e-8.
* **The box holds the cloud**: the density on the walls is below 1e-3 of
  the peak (measured: 4e-5). This check exists because an earlier version
  of this example used a $[-3.5, 3.5]^2$ box that *truncated* the
  $\Omega = 0.88$ cloud (Thomas-Fermi radius ~4.6) and squeezed the
  vortices into a square -- a box artifact that looked like physics.
* **The energy**, recomputed from the sampled fields with finite differences
  and trapezoid rule -- none of SEL's spectral machinery -- agrees with the
  reported objective (2.5865) to ~3e-3.
* **The topology and the layout**: exactly eight deep zeros of
  $|\psi|^2$ -- one at the centre and seven in a ring, the true state at
  this rotation -- and around every one the circulation integral
  $\frac{1}{2\pi}\oint \nabla\arg\psi \cdot d\mathbf{l}$ comes out $+1.0000$
  -- quantised, and all co-rotating with $\Omega$, as physics demands.

The seed matters and is honest about it: $u = v = 0$ is a stationary saddle
and a rotationally symmetric start has no way to choose vortex positions, so
`bec.sel`'s own start (`su`, `sv`: $z^8 - R^7 z$ under an envelope, $R = 2.3$)
imprints one central core and a ring of seven, each with a $2\pi$ winding
(F73). The energy decides what survives: the solve is
free to move, merge or expel them, and the final positions, the ring
radius and the energy are the minimiser's own at $\Omega = 0.88$, $g = 80$.
lbfgs stalls at line-search limits on this landscape; the program's
strategy is `lbfgs >> lbfgs >> lbfgs` (each stage restarts from the last
iterate, clearing the stale curvature memory), and `solve()` keeps a
restart loop as a belt for platforms where three stages are not enough.
