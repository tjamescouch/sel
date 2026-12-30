# H₂⁺: the bond length is an unknown of the solve

The simplest molecule, done without a scan: the proton separation
$R$ sits in the **same selection** as the electronic wavefunction, so one
solve returns the equilibrium geometry and the energy together. In
prolate spheroidal coordinates the Born–Oppenheimer problem is separable
and its exact equilibrium is known to many digits — a benchmark the
variational solve must meet from above.

```math
\begin{aligned}
\min_{v,\,R}\ &\frac{2}{R^2}\int_1^{12}\!\int_{-1}^{1}\big((x^2{-}1)\psi_x^2+(1{-}e^2)\psi_e^2\big)\,de\,dx-\frac{4}{R}\int_1^{12}\!\int_{-1}^{1} x\,\psi^2\,de\,dx+\frac1R \\
\text{s.t.}\ &\int_1^{12}\!\int_{-1}^{1}(x^2{-}e^2)\,\psi^2\,de\,dx=1,\qquad\psi(x,e)=e^{-(0.9+0.26R)(x-1)}\,v(x,e)
\end{aligned}
```

```sel
bond = @[v: (R, R) -> R, Rb: R] U(v, 0.9 + 0.26 * Rb, Rb)
  st int[x: 1.0..Xm, e: -1.0..1.0] (x^2 - e^2) * psi(v, 0.9 + 0.26 * Rb)(x, e)^2 = 1
bond via newton disc v: cheb(20, 10) quad 56 start v: one start Rb: 2.5
```

The energy curve in the picture is a separate `Program.sweep` over the
clamped separation `R0` (data, so each point is its own fresh solve);
its curvature at the minimum gives the vibration frequency.

```
python examples/files/h2plus/run.py          # ~5 min; writes h2plus.png
```

<img src="h2plus.png" width="760" alt="The H2+ energy curve over proton separation, minimum circled at R = 1.9972 Bohr radii and E = -0.60263 Hartree, dissociating toward H + p at -0.5, with the bond length, well depth and harmonic frequency in the title.">

**What is checked** (`run.py`, pinned in `tests/test_h2plus.py`):

- The joint solve lands on the exact Born–Oppenheimer equilibrium:
  $E=-0.602635$ vs $-0.6026346$ (2e-5), $R=1.99719$ vs $1.9971933$
  (1e-3 pinned) — converged, no scan, and **above** the exact energy,
  as a variational bound must be; the test asserts the sign up to the
  benchmark's own ten-digit rounding (the solve can land within
  5e-10 of it, where the sign of the difference is rounding, not
  physics). (At
  $X_m=9$ the box truncation let it dip 3e-8 *below* — the same lesson
  helium taught at its wall.)
- **Bond length** $1.0569$ Å and **well depth** $D_e=2.793$ eV from the
  same witness, by unit conversion alone.
- The curvature of the clamped curve through $R=1.9,2.0,2.1$ gives a
  harmonic frequency of **2322 cm⁻¹** vs the measured
  $\omega_e=2321.7$ (NIST, Huber & Herzberg) — pinned to 25 cm⁻¹,
  which absorbs the finite-difference step (a denser five-point fit
  gives 2324; the measured $\omega_e$ is itself the harmonic
  constant, so the comparison is like for like).
- Every point of the curve converges, the curve brackets the joint
  minimum, and at $R=6$ the energy is on its way to $-0.5$ (H + p far
  apart) — the test now solves $R=4$ and $R=6$ itself, so the far end
  of the curve is pinned, not just drawn.

A note on the ansatz: the exponential envelope's decay rate must track
the molecule, $b = 0.9 + 0.26R$ — fitted once by making $b$ an unknown
and reading off its solved values. The original fixed $b=0.7R$ decays
too fast at $R=4$: the basis there is unresolved, the iterates run to
1e7, and the witness flags it — and the flagged point's energy really
was wrong, by 8e-4 Hartree against the resolved solve. The witness was
right; the fix is a better parametrization, never a looser check.
