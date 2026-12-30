# A 2×10⁻¹⁷ tunnelling splitting, read off float64 witnesses

![The tunnelling splitting over the well separation: subtraction of the two solved energies dies at the float64 floor near 1e-12 and comes back with the wrong sign, while the boundary-flux expression evaluated on the same two witnesses tracks a 40-digit reference down to 2e-17.](tunneling.png)

A particle in the double well $V(x) = (x^2-a^2)^2/8$ tunnels between the
wells at $\pm a$, and the splitting between the lowest even state and the
lowest odd state falls like $e^{-2a^3/3}$: from 0.64 at $a=1$ to
$2.1\times10^{-17}$ at $a=4$ — **smaller than float64 resolution of the
energies themselves**. [tunneling.sel](tunneling.sel) solves the pair with
constrained function unknowns (unit norm; the excited state orthogonal to
the published ground state) and reads the splitting two ways:

- **subtraction** `E1 - E0` of the two objectives, which inherits the
  ~10⁻¹² arithmetic floor of the energies and, below it, returns noise
  with the wrong sign;
- **Herring's boundary-flux formula**, one sel expression over the two
  solved states, evaluated by `run.py` straight off the witnesses:

```math
\mathrm{split}=\frac{v_0(0)\,v_1'(0)}{2\int_0^6 v_0(x)\,v_1(x)\,dx}
```

```
split = v0(0.0) * dpsi(v1)(0.0) / (2 * int[x: 0.0..6.0] v0(x) v1(x))
```

The physics is textbook (the splitting lives in the flux through the
barrier, not in the two energies); the point here is that the formula is
*one line over the published solutions*, and it keeps tracking the
independent 40-digit control for six orders of magnitude after
subtraction has died.

## What is checked

`run.py` sweeps $a$ from 1.0 to 4.0 (16 steps, ~2 min) and asserts, per
step, against a 40-digit mpmath diagonalisation in a parity-split
harmonic-oscillator basis ([reference.py](reference.py), basis converged
to the arithmetic between N = 120 and 160):

- the flux expression matches the reference splitting to **better than
  1 part in 10⁶ at every step** — across seventeen orders of magnitude
  of gap (worst case over the sweep: 1.0×10⁻⁷ relative);
- the energies are float64-good and no better: $E_0$ within 3×10⁻¹⁰ and
  $E_1$ within 10⁻⁸ of the reference up to $a=3.6$ (sometimes *below*
  the true energy — the variational bound only holds to the arithmetic;
  the odd state is a touch softer across platforms), 10⁻⁷ at $a=4$
  where the $[-6,6]$ box squeezes the state; the box error is common to
  both states, so the gap never sees it;
- subtraction agrees with the reference to 1% while the gap is above
  10⁻⁸, and is off by an order of magnitude or more (wrong sign at
  $a\ge3.6$) once the gap is below 10⁻¹⁴;
- **the protection is measured, not assumed**: the flux formula leans on
  parity purity, and both states come out pure to 10⁻⁸
  ($\int v_0(x)v_0(-x) = 1$, $\int v_1(x)v_1(-x) = -1$). A tilted well
  would break this long before the gap reached 10⁻¹⁷;
- `via eigen` (no starting sketch at all) lands the $a=2$ pair within
  4×10⁻¹⁶ of the reference, cross-checking the newton route;
- honesty under the hood: `cheb(96)` on the default 64-point quadrature
  is under-resolved, and sel returns **NOT converged** (the objective
  moves when the rule is refined) instead of the garbage energy.

`tests/test_tunneling.py` pins both ends of the sweep ($a=2.0$ and
$a=4.0$), the parity purity, the eigen cross-check and the quadrature
refusal.

## Run it

```
python examples/files/tunneling/run.py            # ~2-3 min; writes tunneling.png
python examples/files/tunneling/run.py --no-plot
```

Regenerate any reference row from scratch (about 30 s per separation):

```
python examples/files/tunneling/reference.py 2.0 4.0
```
