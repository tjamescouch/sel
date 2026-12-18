# The soap film matches the closed-form catenoid to 1e-4 — and past the limit where no film exists, the witness says why the number is bogus

![area vs separation with the Goldschmidt landmarks, and the necking profiles](catenoid.png)

Two parallel unit rings a distance H apart, and the surface of
revolution of least area between them. The radius profile is written
`exp(-softplus(v) (1 - t^2))`: strictly positive everywhere and exactly
1 on both rings whatever v does, so the boundary conditions cost
nothing.

```math
\min_{v}\ \int_{-1}^{1} 2\pi\,r\,\sqrt{(H/2)^2 + r'^2}\,dt,\qquad r = e^{-\mathrm{softplus}(v)\,(1-t^2)}
```

```sel
catenoid = @[v: R -> R]
  int[t: -1.0..1.0] (2.0 * pi * r(t) * sqrt((H / 2.0)^2 + rp(t)^2))
  where r(t)  = exp(-log(1.0 + exp(v(t))) * (1.0 - t^2))
        rp(t) = '[t] r(t)

catenoid via lbfgs(600) >> newton disc v: cheb(28) quad 64
```

This problem has famous structure, and the example walks all of it.
Below the **Goldschmidt exchange** H_g ≈ 1.0554 the catenoid is the
global optimum; between H_g and the **existence limit** H_c ≈ 1.3255
it is only metastable (two flat disks have less area, 2π); past H_c no
smooth film exists at all. There the optimizer tries to build the
two-disk solution out of a continuous profile, squeezes razor-thin
boundary layers between the quadrature nodes, and the reported area
collapses *below* the physical bound 2π — a number that would be a lie.
The solve refuses it: NOT converged, and the note says the integral is
under-resolved, naming the quadrature as the reason.

`run.py` sweeps H by continuation (each solve warm-starts from the
last), which tracks the metastable branch right up to H = 1.31,
r_neck = 0.62. The bare program solves H = 1.0 from a cold start.

## What is checked

- The landmark values themselves come out of the closed forms in
  `reference.py`: H_c = 1.3255 (tangency of c cosh(H/2c) = 1) and
  H_g = 1.0554 (where the exact area crosses 2π), each to 1e-3 of the
  literature values.
- Every converged film matches the closed form: area vs
  2πc(H/2 + (c/2) sinh(H/c)) to 1e-4, and the whole profile vs
  c cosh(z/c) to 1e-3 — seven separations from 0.60 to 1.31.
- Each converged area sits on the correct side of 2π exactly when H
  sits on the correct side of H_g: the metastability story is measured,
  not narrated.
- At H = 1.35 and 1.50 the solve is NOT converged, the reported area is
  below 2π (the aliasing is real), and the note contains
  "under-resolved" — the refusal and its explanation are both pinned.

`tests/test_catenoid.py` runs the H = 1.0 and H = 1.5 columns in CI.
