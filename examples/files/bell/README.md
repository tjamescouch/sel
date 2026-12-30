# The bead-loaded string: a harmonic string stretched into a bell

*Contributed from a live run (2026-12-17).*

![uniform vs centre-loaded string: densities, solved eigenmodes, and the two pluck spectra](bell.png)

A string pinned at both ends is the textbook eigenproblem: its standing
waves minimise the Rayleigh quotient, each mode orthogonal to the ones
below it — the same deflation ladder as [schrodinger](../schrodinger/README.md) and
[orbitals](../orbitals/README.md), with the density ρ as the inner product's weight:

```math
\min_{v_k}\ \int_0^1\tfrac12\,u_k'(x)^2\,dx\quad\text{s.t.}\quad\int_0^1\rho\,u_k^2=1,\ \ \int_0^1\rho\,u_k u_j=0\ (j\lt k),\qquad\rho(x)=1-\beta\cos 2\pi x,\ \ u_k(x)=x(1-x)\,v_k(x),\qquad k=1,2,3
```

```sel
m2 = @[v2: R -> R] int[x: 0..1] 0.5 * du(bubble(v2))(x)^2
  st int[x: 0..1] rho(x) * bubble(v2)(x)^2 = 1,
     int[x: 0..1] rho(x) * bubble(v2)(x) * bubble(v1)(x) = 0
m2 via newton disc v2: cheb(28) quad 40
```

The witness objective **is** ½ω² — the solver's number is the pitch. With
uniform density the three partials come out in the exact harmonic series
1 : 2 : 3. Loading the middle of the string (ρ = 1 − 0.75 cos 2πx) drags
the fundamental down 15% — its antinode sits right on the load — while the
second mode, whose node sits there, moves by 2%: the series stretches to
the inharmonic **1 : 2.3049 : 3.5818**, which is the recipe for a bell's
clang. `run.py` synthesises both plucks into [bell.wav](bell.wav): the
same note at 220 Hz, first as a string, then as a bell.

## What is checked

- Every solve converges with constraint violation below 1e-7, and the
  frequencies match an independent finite-difference Sturm–Liouville
  eigensolve (scipy `eigh_tridiagonal` on the symmetrised problem, 4000
  points) to 1e-4 relative; the mode shapes match its eigenvectors to the
  FD method's own ~5e-3 accuracy.
- ρ-orthonormality is re-measured by trapezoid on an 801-point grid.
- The uniform string lands on ω_k = kπ to 1e-6 relative, and the loaded
  ratios land on 1 : 2.3049 : 3.5818 to 1e-3.
- The synthesised note is checked too: the three strongest FFT peaks of
  the bell pluck sit at f₀ · (1, 2.3049, 3.5818) within 3 Hz.

## What this example found

The contributed program originally collapsed: modes whose energy exceeds
the augmented Lagrangian's initial penalty (ρ_AL = 10) were driven to the
u ≡ 0 saddle, which is stationary for every multiplier, so no update could
leave it (½ω₂² ≈ 19.7 for the uniform string's second mode — the existing
deflation examples all sit below the threshold). sel now estimates the
starting multipliers by least squares at the seed (SEL-29), which makes a
seeded feasible start stationary for the first subproblem; the default
zero start is untouched.
