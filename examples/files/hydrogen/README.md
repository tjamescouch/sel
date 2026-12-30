# Hydrogen: solve one functional, read off four experiments

The solves produce pure numbers — energies in Hartrees, a density at a
point. Everything a laboratory measures about the hydrogen atom then
follows by unit conversion: the ionization energy, the Lyman-α line, the
21 cm line radio astronomy maps the galaxy with, and the atom's
polarizability. The only inputs are the CODATA constants (the Hartree,
the Bohr radius, the mass ratio, the g-factors); none of the measured
values appear anywhere in the program.

```math
\mathrm{h1s}:\quad\min_{w_1} \int_0^{R_m}\Big(\tfrac12 u'(r)^2-\frac{u(r)^2}{r}\Big)dr\quad\text{s.t.}\quad\int_0^{R_m}u^2=1,\qquad u(r)=\frac{r\,(R_m-r)\,w_1(r)}{225}
```

The 2s state is the same functional orthogonal to the solved 1s. The
polarizability needs no perturbation ladder: the second-order energy in a
unit field is itself a minimum (Dalgarno–Lewis), one more selection
chained on the solved ground state, and $\alpha=-2E^{(2)}=9/2$ exactly.

```math
\begin{aligned}
\mathrm{h1s}=\arg\min_{w_1}\ &\int_0^{R_m}\Big(\tfrac12\,\mathrm{drad}(w_1)(r)^2-\frac{r\,(R_m-r)^2}{50625}\,w_1(r)^2\Big)\,dr \\
\text{s.t.}\quad&\int_0^{R_m}\mathrm{rad}(w_1)(r)^2\,dr=1
\end{aligned}
```

```sel
h1s = @[w1: R -> R] int[r: 0.0..Rm] (0.5 * drad(w1)(r)^2 - (r * (Rm - r)^2 / 50625.0) * w1(r)^2)
  st int[r: 0.0..Rm] rad(w1)(r)^2 = 1
h1s via newton disc w1: cheb(56) quad 96 start w1: sk1
```

```
python examples/files/hydrogen/run.py          # ~15 s; writes hydrogen.png
```

<img src="hydrogen.png" width="900" alt="Left: the 1s and 2s radial probability densities, the 1s peak at one Bohr radius, with the derived constants in the title. Right: the first-order response density in a field, a dipole with charge shifted against the field, polarizability 9/2 exactly.">

**What is checked** (`run.py`, pinned in `tests/test_hydrogen.py`):

- The solved energies are the closed forms: $E_{1s}=-0.5$ to 1e-8,
  $E_{2s}=-0.125$ to 1e-7, $E^{(2)}=-9/4$ to 1e-6 — and every witness is
  converged, not just close.
- **Ionization energy** 13.5983 eV vs the measured 13.5984: the
  conversion applies only the Hartree and the reduced mass; the
  1.5e-4 eV left over is relativity and QED, which the Schrödinger
  equation does not contain.
- **Lyman-α** 121.568 nm vs the measured 121.567.
- **The 21 cm line** from the solved density at the proton
  ($\pi\psi(0)^2=1$ to 1e-7, checked): the Fermi contact formula gives
  1420.5 MHz vs the measured 1420.406 — and with the Dirac value
  $g_e=2$ it gives 1418.8, so the line visibly *sees* the electron's
  anomalous magnetic moment (the test asserts the anomalous value is
  the closer one).
- **Polarizability** $`-2E^{(2)} = 4.500000\,a_0^3`$ vs the exact $9/2$
  (0.667 Å³), to 2e-5.

A note on the ansatz: the envelope that pins $u$ at both ends is divided
by its own maximum so it stays O(1). With the raw $r(R_m-r)$ envelope the
energies come out identically, but the gradient norm stalls around 1e-5
and the witness rightly refuses to call it converged — scale the
parametrization, not the tolerance.
