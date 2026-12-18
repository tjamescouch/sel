# Three classic curves, each one argmin

Three calculus-of-variations classics, each a few lines: the unknown is a
function (`@[v: R -> R]`, a Chebyshev curve chosen by `disc`), the
objective is the physical integral, and the boundary conditions are the
`x (1 - x)` bubble in the `where` block. Every solved curve is checked
against its closed form (`reference.py`).

```math
\min_{y}\ \int_0^1\sqrt{\frac{1+y'^2}{2\,g\,y}}\,dx\qquad\text{(the brachistochrone: fastest descent)}
```

```math
\min_{y}\ \int_0^1 y\,\sqrt{1+y'^2}\,dx\quad\text{s.t.}\quad\int_0^1\sqrt{1+y'^2}\,dx=L\qquad\text{(the hanging chain)}
```

```math
\min_{y\ge 0}\ \int_0^1 n(y)\,\sqrt{1+y'^2}\,dx,\qquad n(h)=e^{\kappa h}\qquad\text{(Fermat: light through a graded medium)}
```

```
python examples/files/curves/run.py            # a few seconds; writes curves.png
```

<img src="curves.png" width="860" alt="Catenary against a cosh, the Fermat ray pinned to the road, and the brachistochrone against the cycloid">

* **`catenary.sel` -- the hanging chain.** Least potential energy at a
  fixed length, the length an *equality on a second integral* of the same
  unknown. The solved chain matches `a cosh((x-1/2)/a) + c` to ~1e-8, the
  constraint certified to 1e-9. It stays exact as the chain lengthens:
  at every slack from 1.1 to 2.5 the sag agrees with the closed form to
  five decimals.
* **`fermat.sel` -- light over a road.** Travel time through air whose
  index grows exponentially upward, with the path forbidden below y = 0.
  At a gentle gradient the ray dips and never touches; raise `bend` and
  the inequality pins a stretch of the ray to the road (28% of the span
  at bend 5), with the Snell invariant n(y)/sqrt(1 + y'^2) constant along
  the free arcs. The for-all-x bound is enforced at collocation points:
  between them the polynomial dips ~1e-3 below the road, shrinking under
  `refine` as disc and quad grow -- the witness certifies the discretised
  problem, and the ladder is the check across discretisations.
* **`brachistochrone.sel` -- the curve of fastest descent.** Newton
  solves it in 8 iterations to a machine-precision gradient with a
  positive-definite Hessian certificate, and the answer is the cycloid to
  5e-5 in time -- on the branch a first guess gets wrong: at depth 0.3
  over width 1, depth/width < 2/pi, so the fastest path dips *below* its
  destination and comes back up. Sweep the depth and the overshoot
  vanishes exactly at that threshold, while the descent time is fastest
  near depth = 2/pi -- physics the solver finds, not told.

The three programs were written by Grok against the public repo; the
checks, tests and this harness are ours. They make a good first read on
function unknowns: pin endpoints with a bubble (or equalities), keep one
selection per mandate, and let data symbols (`slack`, `bend`, `depth`)
carry everything a sweep would vary.
