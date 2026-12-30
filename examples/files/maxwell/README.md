# Maxwell's equations in tensor form

In 2+1-dimensional spacetime the electromagnetic field is one antisymmetric
tensor `F_mn` — `F_01 = Ex, F_02 = Ey, F_12 = -B` — and all of
electromagnetism is two tensor equations: `d_mu F^{mu nu} = J^nu` (indices
raised with `eta = diag(-1, 1, 1)`) and the Bianchi identity
`d_mu Ftil^mu = 0` with the dual `Ftil^mu = 1/2 eps^{mu p q} F_pq`. The
program selects the tensor field of an oscillating dipole by making both
hold, least-squares over all of spacetime at once:

```math
\begin{aligned}
\min_{E,\,B}\ &\int_0^{T}\int_{[0,1]^2}\Big[\big(\nabla \cdot E-\rho\big)^2+\big(\partial_tE-\nabla \times B+j\big)^2+\big(\partial_tB+\nabla \times E\big)^2\Big]\,dA\,dt \\
&E=B=0\ \text{at }t=0,\qquad E_x=0\ \text{at }y=0,1,\qquad E_y=0\ \text{at }x=0,1
\end{aligned}
```

```
em = @[p: (R, R, R) -> R, q: (R, R, R) -> R, r: (R, R, R) -> R]
  int[t: 0..Tend, x: 0..1, y: 0..1]
    ((gauss(t, x, y) - rho(t, x, y))^2 + (ampx(t, x, y) - jx(t, x, y))^2
     + (ampy(t, x, y))^2 + (faraday(t, x, y))^2)
  where
    f1(t, x, y) = t y (1 - y) p(t, x, y)
    ...
    Fup(t, x, y)[m, n] = eta[m, mu] eta[n, nu] F(t, x, y)[mu, nu]
    Ftil(t, x, y)[m] = 0.5 eps[m, mu, nu] F(t, x, y)[mu, nu]
```

```
python examples/files/maxwell/run.py          # about 2 minutes; writes maxwell.png
```

<img src="maxwell.png" width="860" alt="The light cone of a radiating dipole, and the E and B fields at the final time">

* **The unknown is the field-strength tensor itself** — no potential, no
  gauge fixing. Three Chebyshev fields over spacetime, 9,216 coefficients,
  solved in one matrix-free Newton step (the problem is a quadratic, and the
  witness certifies a strict positive-definite minimum).
* **Causality is found, not imposed.** Nothing in the program says fields
  propagate at c = 1; the light cone in the picture is where the residuals
  send them. The factors `t`, `y (1 - y)`, `x (1 - x)` make the initial
  condition and the conducting walls exact by construction.
* **The index machinery is checked against numpy.** `Fup` and `Ftil` are
  real `eta`/`epsilon` contractions in the program, and `run.py` matches
  them against explicit `einsum`s of the same solved tensor to 0 ulp.
* **The check is a different method entirely.** An independent FDTD solve
  (300 Yee leapfrog steps on a 240×240 staggered grid) agrees with the
  spacetime least-squares solution to ~1e-3 relative L2 in all three field
  components — and the SEL field is a *function*, so it is evaluated
  directly at the Yee grid's staggered points and times.
* **The source conserves charge by construction**: `rho = -Sq(t) dG/dx`
  with `Sq' = s`, so `d_mu J^mu = 0` exactly — the solvability condition
  Gauss's law needs.
