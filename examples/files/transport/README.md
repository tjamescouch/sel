# Optimal transport, by its dual

Two clouds of points — the glyphs `@` and `λ`, the language's own argmin and
lambda — and the entropic transport plan between them, found by maximising
the dual over one potential per point:

```math
\max_{f,\,g}\ f^{ \top}a+g^{ \top}b-\epsilon\sum_{i,j}a_i\,b_j\,e^{(f_i+g_j-c_{ij})/\epsilon},\qquad c_{ij}=\|X_i-Y_j\|^2\quad\text{(entropic optimal transport, dual)}
```

```
cost[i, j] = ||X[i] - Y[j]||^2

plan = @+[f: [n], g: [m]] f . a + g . b
         - eps (+[i] +[j] a[i] b[j] exp((f[i] + g[j] - cost[i, j]) / eps))
plan via lbfgs

P[i, j] = a[i] b[j] exp((f[i] + g[j] - cost[i, j]) / eps)
```

```
python examples/files/transport/run.py        # about a minute; writes transport.png
```

<img src="transport.png" width="860" alt="Displacement interpolation carrying the glyph @ into the glyph lambda">

* **The dual is the natural selection.** The primal is a distribution over
  n x m pairs with two marginal constraints; the dual is smooth, concave and
  unconstrained over n + m numbers, so `via lbfgs` applies directly —
  4,000 duals against a 3,960,000-entry kernel solve in about 2 s, in
  114 iterations.
* **The witness's gradient norm *is* feasibility.** The dual's gradient is
  exactly the marginal mismatch `(a - P1, b - P'1)`, so "gradient norm
  3.6e-09" literally certifies that the plan's marginals match `a` and `b`.
  (On small instances the witness also notices the dual's shift gauge
  `(f + c, g - c)` and reports the flat direction.)
* **The check is a different algorithm.** `run.py` solves the same problem
  with log-domain Sinkhorn iterated to a 1e-12 fixed point: the two plans
  agree entrywise to ~1e-5 of the largest entry, the transport costs to 3e-9.
* **The picture is the solved program.** Each source point moves on a
  straight line to its barycentric image `(P Y)[i] / a[i]` — displacement
  interpolation, McCann's geodesic between the two glyphs.
