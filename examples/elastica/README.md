# The buckled rod lands on the exact elliptic pitchfork, from a cold start, to 2e-9

![pitchfork, rod shapes, and the energy split at pi^2](elastica.png)

Euler's elastica: a thin rod of unit length compressed end to end by a
load λ. The angle θ(s) carries bending energy ½θ'², the load does work
through λ cos θ, and one equality constraint pins the two ends to the
same height:

```math
\min_{\theta}\ \int_0^1\Big(\tfrac12\,\theta'(s)^2 + \lambda\cos\theta(s)\Big)\,ds\qquad \text{s.t.}\ \int_0^1 \sin\theta(s)\,ds = 0
```

```sel
elastica = @[th: R -> R]
  int[s: 0.0..1.0] (0.5 * thp(s)^2 + lam * cos(th(s)))
  st int[s: 0.0..1.0] sin(th(s)) = 0.0
  where thp(s) = '[s] th(s)

elastica via newton disc th: cheb(20) quad 48
```

The straight rod θ = 0 satisfies the constraint and the first-order
conditions at **every** load — but above Euler's critical load
λ_c = π² it is a constrained saddle, not a minimum. The solver's
curvature check on the constraint tangent space sees that and walks
down to the buckled branch. No seed, no homotopy: every point in the
figure is a cold start.

On the buckled branch the Euler–Lagrange equation is the pendulum
equation θ'' = −λ sin θ with free ends, which has a closed-form
solution in Jacobi elliptic functions — so the whole example is checked
against exact formulas, not another numeric solver.

## What is checked

- Below λ_c = π²: the straight rod is the minimum. The solve returns
  E = λ to 1e-6 and max |θ| < 1e-3 — the curvature check must NOT
  evict a true minimum.
- Above λ_c, from the same cold start: E < λ (the saddle is escaped),
  and the buckled amplitude sits on the exact pitchfork
  √λ = 2 K(sin(θ_max/2)) to 1e-6 (K the complete elliptic integral;
  θ_max → 0 recovers λ_c = π²).
- The whole profile matches the closed form
  θ(s) = 2 arcsin(k · cd(√λ·s, k)), k = sin(θ_max/2), to 1e-6
  (measured: 2e-9 at λ = 10.5).
- The reported energy matches the exact profile's energy by fine
  quadrature to 1e-5.

`tests/test_elastica.py` runs the λ = 4 and λ = 10.5 columns of this
table in CI; `run.py` sweeps all six loads.

Push past λ = 20 and the story continues: at λ = 25 the arch at
E ≈ 13.86 competes with the upside-down tension state θ = 180°,
E = −25 — two valid local minima of one program.
