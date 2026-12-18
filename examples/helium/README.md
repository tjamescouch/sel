# Helium — the first unsolvable atom, to six decimals

Two electrons, one nucleus: the system that ended closed-form quantum
mechanics. The trick that makes it one smooth selection is **perimetric
coordinates** (Pekeris 1958): $x = -r_1+r_2+r_{12}$,
$y = r_1-r_2+r_{12}$, $z = r_1+r_2-r_{12}$ turn the triangle
inequalities into a box $x,y,z \ge 0$, and the volume element
$r_1 r_2 r_{12}\,dx\,dy\,dz$ **cancels every Coulomb singularity** —
both nuclear cusps and the electron–electron cusp — leaving a
polynomial-weighted integrand a Chebyshev basis can love.

```math
E=\min_\psi\int\Big(\tfrac12\big[r_1r_2r_{12}(\Psi_1^2+\Psi_2^2+2\Psi_u^2)+r_2(r_1^2-r_2^2+r_{12}^2)\Psi_1\Psi_u+r_1(r_2^2-r_1^2+r_{12}^2)\Psi_2\Psi_u\big]+\big(r_1r_2-Z\,r_{12}(r_1+r_2)\big)\psi^2\Big)\quad\text{st}\quad\int r_1r_2r_{12}\,\psi^2=1
```

```sel
atom = @[v: (R, R, R) -> R]
  int[x: 0.0..L, y: 0.0..L, z: 0.0..L] ( ... the Hylleraas kinetic form ...
     + (r1c(y, z) * r2c(x, z) - Z * uc(x, y) * (r1c(y, z) + r2c(x, z))) * psi(v)(x, y, z)^2)
  st int[x: 0.0..L, y: 0.0..L, z: 0.0..L] r1c(y, z) * r2c(x, z) * uc(x, y) * psi(v)(x, y, z)^2 = 1
atom via lbfgs >> newton disc v: cheb(6, 6, 6) quad 18 start v: one
```

```
python examples/helium/run.py          # ~4 min; writes helium.png
```

<img src="helium.png" width="900" alt="Left: one electron's radial density between the bare Z=2 and screened Z=27/16 hydrogenic curves. Right: the exchange-symmetric pair density D(r1, r2).">

**What is checked** (`run.py`, pinned in `tests/test_helium.py`):

- **The yardstick first**: with the electron–electron repulsion turned
  off the same functional must give $E = -Z^2 = -4$ exactly — it gives
  −4.00000005, validating the three-dimensional kinetic quadratic form
  and the quadrature in one stroke.
- **The atom**: $E = -2.9037255$ against Pekeris's −2.903724377 —
  **1.1 × 10⁻⁶ Hartree from a 216-coefficient basis**, in ~100 s.
- **The experiment**: the first ionization energy
  $\chi = (E_{\mathrm{He}^+} - E)\,\mu/m_e$ = 24.58825 eV against the
  measured 24.587389 — the 8.6 × 10⁻⁴ eV remainder is mass
  polarization, relativity and QED, none of which this functional
  contains.
- **The witness refuses the certificate, and it is right**: the solve
  converges (gradient 10⁻¹²) but is *not certified* — "unresolved basis
  for 'v'", pinned as an assertion. 216 degrees of freedom is not
  spectroscopy-grade resolution, and the machine says so by name
  instead of rounding up.
- **Exchange symmetry emerges**: nothing in the program imposes
  $\psi(r_1, r_2) = \psi(r_2, r_1)$, yet the solved pair density is
  symmetric to 5 × 10⁻⁹. $\langle r \rangle$ = 0.9275 $a_0$ against
  Pekeris's ≈0.9295 (0.2%).

Two resolution lessons, measured not guessed: **quadrature must outpace
the basis** (at quad 12 the discrete Rayleigh quotient goes
non-variational and lands *below* −4 — runs the witness refused), and
216 unknowns in the right coordinates beat 512 in the same coordinates
with skimpier quadrature by 20× in time and 6× in error.
