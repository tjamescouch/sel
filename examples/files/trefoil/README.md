# The charged trefoil

A trefoil knot carries a Gaussian tube of charge inside a grounded box. Its
electrostatic potential solves the 3-D Poisson equation — stated, like
everything in SEL, as the energy minimisation it is:

```math
\min_{u}\ \int_{[0,1]^3}\Big(\tfrac12|\nabla u|^2-\rho\,u\Big),\quad u|_{\partial}=0,\qquad\rho=\tfrac1M\sum_k e^{-\|x-c_k\|^2/2s^2}\ \ \text{(}c_k\text{ on a trefoil knot)}
```

```
field = @[w: (R, R, R) -> R]
  int[x: 0..1, y: 0..1, z: 0..1]
    (0.5 (('[x] u(x, y, z))^2 + ('[y] u(x, y, z))^2 + ('[z] u(x, y, z))^2)
     - rho(x, y, z) u(x, y, z))
  where u(x, y, z) = x (1 - x) y (1 - y) z (1 - z) w(x, y, z)
field via newton disc w: cheb(12, 12, 12) quad 32
```

```
python examples/files/trefoil/run.py          # about 10 s; writes trefoil.png
```

<img src="trefoil.png" width="720" alt="The trefoil knot floating over the potential it induces on the mid-plane slice">

* **The unknown is a function of three variables** — 12^3 = 1,728 Chebyshev
  coefficients, so Newton runs matrix-free (conjugate gradients on
  Hessian-vector products), and the witness certifies a strict minimum from
  the Hessian.
* **The charge is data.** `rho` is a sum of Gaussians over curve samples
  `cx, cy, cz` passed in from Python; swap in any other curve and the same
  five lines solve its field.
* **The check is independent.** `run.py` solves the same Poisson problem
  with a sine-spectral (DST) method on a 64^3 grid: the energies agree to
  ~1e-5 relative, the centre potential to ~0.4% — two different
  discretisations of one continuous problem.
