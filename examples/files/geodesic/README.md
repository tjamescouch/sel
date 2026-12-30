# Geodesics: the metric tensor is the program

A fan of K paths, each pinned at both ends, all minimising the energy of a
metric `g_ab` in **one** selection — the index expression
`g(mid)[a, b] v[a] v[b]` is the line element on paper:

```math
\begin{aligned}
\min_{p}\ &\sum_{k,t}v_{k,t}^{ \top}\,g(\bar p_{k,t})\,v_{k,t}\quad\text{s.t.}\quad p_{k,0}=\mathit{Pa}_k,\ \ p_{k,T}=\mathit{Pb}_k \\
&v_{k,t}=p_{k,t+1}-p_{k,t},\quad\bar p_{k,t}=\tfrac12(p_{k,t}+p_{k,t+1}),\quad g=I+\nabla h\,\nabla h^{ \top}\ \ \text{(the metric of the surface }z=h(x,y)\text{)}
\end{aligned}
```

```
geo = @[p: [K, T1, 2]] +[k] +[t] +[a] +[b] g(mid[k, t])[a, b] v[k, t, a] v[k, t, b]
  st p[k, 0, a] = Pa[k, a], p[k, T, a] = Pb[k, a]
  where mid[k, t] = (p[k, t] + p[k, t+1]) / 2
        v[k, t] = p[k, t+1] - p[k, t]
        g(u) = [[1 + hx(u[0], u[1])^2, hx(u[0], u[1]) hy(u[0], u[1])],
                [hx(u[0], u[1]) hy(u[0], u[1]), 1 + hy(u[0], u[1])^2]]
```

Two metrics, one program shape: [`bump.sel`](bump.sel) is the metric a
Gaussian hill induces on the plane (`g_ab = delta_ab + h_a h_b` — walking
uphill costs length), and [`halfplane.sel`](halfplane.sel) swaps in
`g_ab = delta_ab / y^2`, the Poincaré half-plane.

```
python examples/files/geodesic/run.py         # about 15 s; writes geodesic.png
```

<img src="geodesic.png" width="860" alt="A fan of geodesics lensed around a hill, and hyperbolic geodesics matching their exact circles">

* **Lensing falls out.** Parallel rays bend around the hill because the
  metric makes the summit expensive — gravitational lensing as four lines.
  Where straight-line boundary data admits several geodesics (left of the
  bump, right of the bump), the energy argmin picks one and `solve_bvp`
  seeded elsewhere finds the others: multiple images.
* **Checked against the geodesic ODE.** Every curve of the fan satisfies
  `x'' + Gamma(x) x' x' = 0` — scipy's `solve_bvp` with the closed-form
  Christoffels of a graph metric lands within 3e-5 of each solved path.
* **Hyperbolic geometry is exact.** Each half-plane geodesic lies on its
  circle centred on the boundary to 2e-4, and the fan's minimal energy
  matches the closed-form `acosh` distances to a part in 1e5
  (`E_min = d^2 / T`: constant-speed parametrisation is what energy
  minimisation enforces).
* **One selection, 24 curves** — the fan is a single unknown `[K, T1, 2]`,
  6,192 numbers chosen at once; solving them jointly is what lets a later
  coupling (say, curves that repel each other) be a one-line edit.
