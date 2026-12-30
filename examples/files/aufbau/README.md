# The shells, and why 4s fills before 3d

Every orbital $(n, l)$ of hydrogen is one selection: minimise the radial
energy at angular momentum $l$, orthogonal to the states below it with the same $l$.
For the bare Coulomb potential every $l$ at the same $n$ lands on
$E = -1/(2n^2)$ — the accidental degeneracy, reproduced here to 1e-7
across eight states up to 4f. Then screen the nucleus (charge $Z_c$ up
close, 1 from far away) and the degeneracy breaks **by penetration**:
s states dive toward the unscreened core, d states barely notice, and
4s drops *below* 3d — the aufbau inversion that writes the fourth row
of the periodic table.

```math
\begin{aligned}
\min_{w}\ &\int_0^{R_m}\Big(\tfrac12u'^2+\frac{l(l+1)}{2r^2}u^2-\frac{Z(r)}{r}u^2\Big)dr\quad\text{s.t.}\quad\int_0^{R_m} u^2=1,\ u\perp\text{same-}l\text{ states below} \\
&u(r)=\frac{r^{l+1}\,(R_m-r)\,w(r)}{n_l},\qquad n_l=\Big(\frac{(l+1)R_m}{l+2}\Big)^{l+1}\frac{R_m}{l+2}
\end{aligned}
```

```sel
z4s = @[v4: R -> R] int[r: 0.0..Rm] (0.5 * d0(v4)(r)^2 - scr(r) * r * q0(r) * v4(r)^2)
  st int[r: 0.0..Rm] r0(v4)(r)^2 = 1,
     int[r: 0.0..Rm] r0(v4)(r) * r0(v1)(r) = 0,
     int[r: 0.0..Rm] r0(v4)(r) * r0(v2)(r) = 0,
     int[r: 0.0..Rm] r0(v4)(r) * r0(v3)(r) = 0
z4s via eigen disc v4: cheb(88) quad 150
```

The envelope $r^{l+1}(R_m-r)$ carries the exact $r^{l+1}$ origin
behaviour per $l$ — so the centrifugal $u^2/r^2$ and Coulomb $u^2/r$
terms are polynomial-weighted, no $1/r$ anywhere — and each envelope is
divided by its own maximum to stay O(1).

Every rung is a quadratic energy with a unit norm and orthogonality to
the states below — exactly a generalized eigenproblem — so twelve of
the fifteen are solved `via eigen`: the global optimum of the discrete
problem, no starting sketch, no iteration. The three rungs at high $l$
(c3d, c4f, z3d) stay on `newton`: their $r^3$ and $r^4$ envelopes
leave the norm form with numerically null directions, and the eigen
witness **refuses to certify** them by name. The caveat is the
boundary of trust: eigen now minimises over the directions the norm
misses to rounding (dropping them wholesale used to raise z3d by
2e-4), so on z3d it agrees with the iterative route to 1e-6 — but the
agreement arrives *with the caveat*, uncertified, and the check below
pins both the caveat and the agreement.

```
python examples/files/aufbau/run.py          # ~45 s; writes aufbau.png
```

<img src="aufbau.png" width="900" alt="Left: level diagram, bare Coulomb shells degenerate in l, the screened nucleus splitting them by penetration with 4s diving below 3d. Right: the 3d and 4f orbital clouds from the solved radial functions.">

**What is checked** (`run.py`, pinned in `tests/test_aufbau.py`):

- **The Coulomb degeneracy is real in the solve**: 2s and 2p agree to
  1e-7, the 3s/3p/3d triple spreads less than 1e-7, 4s and 4f agree to
  5e-6 — eight separate selections with different centrifugal terms
  landing on the same four numbers, because the potential is $1/r$ and
  for no other reason.
- **Every screened level matches an independent finite-difference
  eigensolver** (Richardson-extrapolated over the grid spacing) to a few
  parts in 1e-6 relative — most to 1e-9 or better. The extrapolation
  matters: the raw 16,000-point FD value for the deep 1s is 7e-3 *above*
  the variational solve, and the extrapolation closes exactly that gap;
  the solve was right and the naive yardstick was not.
- **Penetration orders the split shell**: $`E_{3s} \lt E_{3p} \lt E_{3d}`$,
  and the inversion $`E_{4s} = -0.0932 \lt E_{3d} = -0.0769`$ — while the
  Coulomb column keeps 4s a full shell above 3d.
- Every witness is converged, and every rung solved `via eigen` or
  `via newton` on an $l \le 1$ envelope is *certified* (no caveats),
  including the screened 1s at $E = -25.609$, three orders of magnitude
  deeper than the valence states on the same Chebyshev basis.
- **The eigen caveat is load-bearing**: solving z3d `via eigen` anyway
  must produce the "numerically null norm directions" caveat, and its
  energy must agree with the iterative route's within 1e-6 — eigen
  minimises over the near-null directions rather than dropping them,
  and the caveat still marks the answer uncertified. Pinned in
  `tests/test_aufbau.py`.

The three iterative rungs' starts are sketched from the FD reference —
a start is a sketch, never evidence; the energies above are the
evidence. The eigensolved rungs need no start at all. The screening here is a model potential
($Z_c = 8$, length 1 $a_0$), not a self-consistent atom: the point is
the mechanism, and the mechanism needs only a core that s states can
reach and d states cannot.
