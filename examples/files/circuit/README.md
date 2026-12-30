# Circuits as selections

SPICE finds a circuit's operating point by Newton-iterating Kirchhoff's
equations, with famous rescue heuristics (gmin stepping, source stepping)
for when Newton fails. But circuit theory has a variational core that the
simulator never uses: for large classes of circuits the operating point is
the argmin of an explicit functional. This example takes four steps into
SPICE territory, each one selection, each checked against an independent
solver -- and the fourth step marks, honestly, where the variational story
ends.

```math
\min_{v}\ \tfrac12\sum_e g_e\,(B^{\mathrm r}v+s^{\mathrm r})_e^2+\sum_d\Big(I_sV_T\big(e^{u_d/V_T}-1\big)-I_s\,u_d\Big),\qquad u=B^{\mathrm d}v+s^{\mathrm d}\quad\text{(the co-content; its stationarity is KCL)}
```

```
python examples/files/circuit/run.py        # ~10 s; writes circuit.png
```

<img src="circuit.png" width="820" alt="Ladder resistance converging to the golden-ratio conjugate, the bridge's diode operating points on Shockley's curve, the rectifier transient against Radau, and the tunnel diode's two co-content wells">

* **`ladder.sel` -- Maxwell 1873.** A linear resistor network's potentials
  minimise the dissipated heat; the minimiser of that quadratic *is*
  Kirchhoff's current law. An 8-section ladder agrees with the exact nodal
  solve to `0.0` and with the continued-fraction closed form to `1e-10`,
  on its way to the infinite ladder's $(\sqrt{5}-1)/2$.

```math
\mathrm{op}=\arg\min_{v\in\mathbb R^{n_f}}\ \tfrac12\sum_e g_e\,(Bv)_e^2-\sum_i I_i\,v_i
```

```sel
op = @[v: [nf]] 0.5 * sum(g * (B v)^2) - sum(I * v)
```

* **`bridge.sel` -- Millar 1951.** For voltage-controlled monotone
  elements the operating point minimises the circuit's *co-content*: half
  $`g\,(\Delta v)^2`$ per resistor plus $`\int i\,dv`$ per diode -- and
  Shockley's law makes the diode term convex, so a full diode bridge
  solves with a convergence certificate. The checks assemble Kirchhoff's
  law directly (`|KCL| = 6e-11`) and reproduce the folklore: **scipy's
  Newton on the same equations genuinely fails from the start
  `(4, 2, 0.5)`** -- pinned by a test -- while the convex argmin has no
  bad starts. SPICE's gmin heuristic appears here as what it really is:
  two honest 1 micro-siemens bleeder resistors in the data.
* **`rectifier.sel` -- .TRAN as one selection.** The half-wave rectifier's
  whole waveform is a single function unknown `h: R -> R` with
  `v(t) = t h(t)` pinning the initial condition, and the circuit's ODE is
  an integrated least-squares residual. The solved three-cycle ripple
  matches stiff Radau integration to `2.1e-3` -- with the diode knee
  (`vt = 0.12`) setting the spectral resolution the Chebyshev basis must
  pay for.
* **`tunnel.sel` -- the honest boundary.** A tunnel diode's N-shaped law
  makes the co-content non-convex: two wells, two stable operating points,
  and the checks pin both against the load line's roots. The argmin picks
  the deeper well; the physical circuit picks by history -- a cold start
  settles in the *shallower* well (`0.300`, co-content `0.04145`) while
  minimum heat lives at `0.741` (`0.04055`). Selection is not simulation
  once the device remembers; a flip-flop is a feature of the physics, not
  a bug in the solver.

What this is not: no BSIM device models, no event-driven switching, no
netlist parser -- circuits enter as incidence matrices in the data, and
the hard square-wave transients a production SPICE lives on would defeat
the global Chebyshev basis here.
