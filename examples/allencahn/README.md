# Two phases forced to meet: the bridge is certified, its twin is exactly −u, and the wall matches 1D theory within 7%

![the bridge, its conjugate twin, and the wall against the tanh profile](allencahn.png)

Allen–Cahn on the square, twice.

**`ac` is frustrated.** The boundary term x² − y² forces the +1 phase on
the left and right edges and the −1 phase on the top and bottom, so the
phases must meet inside. The minimum is a bridge — one phase connects
its two edges through the centre, the other is cut in two — and a cold
start lands on it with a positive-definite Hessian:

```math
\min_{v}\ \int_{-1}^{1}\int_{-1}^{1}\Big(\tfrac{\varepsilon^2}{2}|\nabla u|^2 + \tfrac14\,(u^2-1)^2\Big)\,dx\,dy,\qquad u = (x^2{-}y^2) + (1{-}x^2)(1{-}y^2)\,v
```

```sel
ac = @[v: (R, R) -> R]
  int[x: -1..1, y: -1..1] (
    0.5 * eps^2 * (dx(u)(x, y)^2 + dy(u)(x, y)^2)
    + 0.25 * (u(x, y)^2 - 1.0)^2
  )
  where u(x, y) = (x^2 - y^2) + (1.0 - x^2) * (1.0 - y^2) * v(x, y)

ac via lbfgs(500) >> newton disc v: cheb(18, 18) quad 28
```

**`well` is the bare double well.** The uniform state u = 0 is a perfect
stationary point and a perfect saddle. From a cold start the solver
refuses it and says why; `seeds 3` on the via line drops into a pure
phase at essentially zero energy.

## What is checked

- The bridge converges cold at E = 0.495376 and its note says
  "positive definite" — found *and* certified.
- Flipping the frustration to y² − x² conjugates the whole problem
  under u → −u, so the two programs must agree exactly: the energies
  match to 1e-12 and the fields to 1e-9 (measured: 4e-16 and 5e-13).
  Equivalent programs agree, or something is wrong.
- The phase wall's slope at its zero crossing matches the 1D
  Allen–Cahn profile tanh(d / (√2 ε)) — slope 1/(√2 ε) — within 10%
  (measured: 6.3% off, the curvature correction).
- The bare well from a cold start: NOT converged, E = 1.0 (the u = 0
  plateau), and the note contains "saddle". With seeds: converged,
  E < 1e-8, and |u| = 1 to 1e-4 everywhere — a pure phase.

`tests/test_allencahn.py` pins the bridge, the conjugate-twin
agreement, and the saddle refusal in CI.
