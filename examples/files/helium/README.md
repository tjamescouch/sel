# Helium — the first unsolvable atom, to 2.7 microhartree

Two electrons, one nucleus: the system that ended closed-form quantum
mechanics. The trick that makes it one smooth selection is **perimetric
coordinates** (Pekeris 1958): $x = -r_1+r_2+r_{12}$,
$y = r_1-r_2+r_{12}$, $z = r_1+r_2-r_{12}$ turn the triangle
inequalities into a box $x,y,z \ge 0$, and the volume element
$`r_1 r_2 r_{12}\,dx\,dy\,dz`$ **cancels every Coulomb singularity** —
both nuclear cusps and the electron–electron cusp — leaving a
polynomial-weighted integrand a Chebyshev basis can love.

One energy density `den(v, alq, Zq, ee)` serves three selections: the
atom, the repulsion-off yardstick, and — with $Z = 1$ — the **hydrogen
negative ion**, which only exists through correlation.

```math
\begin{aligned}
\min_v\ \int_{[0,L]^3}\Big(&\tfrac12\big[r_1r_2r_{12}(\Psi_1^2+\Psi_2^2+2\Psi_u^2)+r_2(r_1^2-r_2^2+r_{12}^2)\Psi_1\Psi_u+r_1(r_2^2-r_1^2+r_{12}^2)\Psi_2\Psi_u\big] \\
&+\big(r_1r_2-Z\,r_{12}(r_1+r_2)\big)\psi^2\Big)\,dx\,dy\,dz\quad\text{s.t.}\quad\int_{[0,L]^3} r_1r_2r_{12}\,\psi^2=1 \\
\psi=e^{-\alpha(x+y+2z)/2}\,v(x,y,z),\ \ &r_1=\tfrac{y+z}{2},\ \ r_2=\tfrac{x+z}{2},\ \ r_{12}=\tfrac{x+y}{2} \\
&\Psi_1=\psi_y+\psi_z-\psi_x,\ \ \Psi_2=\psi_x+\psi_z-\psi_y,\ \ \Psi_u=\psi_x+\psi_y-\psi_z
\end{aligned}
```

```sel
atom = @[v: (R, R, R) -> R]
  int[x: 0.0..La, y: 0.0..La, z: 0.0..La] den(v, al, Z, 1.0)(x, y, z)
  st int[x: 0.0..La, y: 0.0..La, z: 0.0..La] nrm(v, al)(x, y, z) = 1
atom via lbfgs >> newton disc v: cheb(6, 6, 6) quad 20 start v: one

anion = @[va: (R, R, R) -> R]
  int[x: 0.0..Lb, y: 0.0..Lb, z: 0.0..Lb] den(va, alb, 1.0, 1.0)(x, y, z)
  st int[x: 0.0..Lb, y: 0.0..Lb, z: 0.0..Lb] nrm(va, alb)(x, y, z) = 1
anion via lbfgs >> newton disc va: cheb(6, 6, 6) quad 20 start va: one
```

```
python examples/files/helium/run.py          # ~8 min; writes helium.png
```

<img src="helium.png" width="900" alt="Left: one electron's radial density against the bare Z=2 and screened Z=27/16 hydrogenic curves. Middle: the exchange-symmetric pair density D(r1, r2). Right: the diffuse halo of the hydrogen negative ion next to helium.">

**What is checked** (`run.py`, pinned in `tests/test_helium.py`):

- **The yardstick first**: with the electron–electron repulsion turned
  off the same functional must give $E = -Z^2 = -4$ exactly — it gives
  −4.0000001, validating the three-dimensional kinetic quadratic
  form and the quadrature in one stroke.
- **The atom, as a true bound**: $E = -2.9037217$ against Pekeris's
  −2.903724377 — 2.7 × 10⁻⁶ Hartree **above** it, from a
  216-coefficient basis, and the test asserts the sign: a variational
  energy must sit above the exact one.
- **The experiment**: the first ionization energy
  $`\chi = (E_{\mathrm{He}^+} - E)\,\mu/m_e`$ = 24.5881 eV against the
  measured 24.587389 — the small remainder is mass polarization,
  relativity and QED, none of which this functional contains.
- **H⁻ is bound, by correlation alone**: without correlation the best
  a proton can do with two electrons is bind one and send the other to
  infinity, at $E = -0.5$ — no negative ion. The same density at $Z=1$
  gives −0.527644, between the exact −0.527751 and that −0.5, so the
  bound is variational and the binding is real. The electron affinity
  0.7518 eV checks against the measured 0.754195 to 3 × 10⁻³.
- **An independent algorithm agrees**: `via eigen` solves the same
  discrete problem as the generalized eigenproblem it is — the global
  optimum, no starting point, in a fifth of the time — and lands within
  7 × 10⁻⁹ of the iterative route, while *naming* the 63 numerically
  null basis directions (condition 2 × 10¹³) the iterate silently
  worked around.
- **The witness refuses the certificate, and it is right**: the solve
  converges (gradient 10⁻¹²) but is *not certified* — "unresolved basis
  for 'v'", pinned as an assertion. 216 degrees of freedom is not
  spectroscopy-grade resolution, and the machine says so by name
  instead of rounding up.
- **Exchange symmetry emerges**: nothing in the program imposes
  $\psi(r_1, r_2) = \psi(r_2, r_1)$, yet the solved pair density is
  symmetric to ~10⁻⁸. $\langle r \rangle$ against Pekeris's ≈0.9295
  $a_0$ to 1%.

Three resolution lessons, measured not guessed: **quadrature must
outpace the basis** (at quad 12 the discrete Rayleigh quotient goes
non-variational and lands *below* −4 — runs the witness refused);
**the box must hold the state** (at $L = 12$ the energy dips 1.1 × 10⁻⁶
*below* Pekeris — no bound theorem survives truncating the functional's
domain — and at $L = 16$ it is a bound again; the anion's halo needs
$L = 24$ and a slower envelope); and **basis and quadrature are one
budget** — 512 coefficients over skimpier quadrature go non-variational
where 216 over quad 20 hold the bound, and buying the bigger basis its
matching quadrature costs ~20× the time.
