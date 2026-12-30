# Shortest paths

Pathfinding as a selection. Walk a 32x32 grid paying each cell's cost;
`paths.sel` computes the cost-to-goal field twice — as a Bellman value-iteration
recurrence (no selection, like `fbp` in ct), and as one argmax over the field
with an inequality per neighbour: the linear-programming dual of shortest path.
A* and Dijkstra appear as the independent references; they are fast ways of
reaching the same field, not different answers.

```math
V_k(i)=\min\big(V_{k-1}(i),\ c_i+\min_{j\sim i}V_{k-1}(j)\big)\qquad\qquad\max_{v}\ \bar v\quad\text{s.t.}\quad v_i-v_j\le c_i\ \ (j\sim i),\quad v_{\mathrm{goal}}=0
```

```
python examples/files/paths/run.py          # a few seconds; writes paths.png
```

<img src="paths.png" width="800" alt="Terrain with two walls, the cost-to-goal field from the argmax, and the cells A* and Dijkstra settle">

```math
\begin{aligned}
V_k&=\min\big(V_{k-1},\ c+\mathrm{near}(V_{k-1})\big),\qquad k=0,\dots,K \\
\mathrm{field}&=\arg\max_{u\in\mathbb R^{n\times n}}\ \mathrm{mean}(v),\qquad v=u\odot M \\
&\qquad\text{s.t.}\quad v-\mathrm{up}(v)\le c,\ \ v-\mathrm{dn}(v)\le c,\ \ v-\mathrm{lf}(v)\le c,\ \ v-\mathrm{rt}(v)\le c
\end{aligned}
```

```sel
V[k: 0..K] = min(V[k-1], c + near(V[k-1]))

field = @+[u: [n, n]] mean(v)
  st v - up(v) <= c, v - dn(v) <= c, v - lf(v) <= c, v - rt(v) <= c
  where v = u * M
```

* Checks: the recurrence reaches its exact fixed point; it equals Dijkstra to
  0.0; the argmax matches it to 2e-5 and scipy's LP solver (HiGHS) on the same
  dual matches to 0.0; A* agrees with everything exactly while settling 838
  cells to Dijkstra's 993; and walking downhill through the field pays exactly
  `V[start]`.
* The clamped indices in `near` make a border cell its own neighbour, which is
  harmless under `min`.
* Like a transport potential, the dual field is defined up to a constant.
  Reading the objective relative to the goal keeps that gauge freedom in the
  problem -- an exact null direction the iterates can drift along with zero
  gradient, which is precisely what they did on some platforms. The mask
  `v = u * M` zeroes the goal cell by construction, removing the gauge
  without an equality constraint (an AL equality here settles at ~2e-6 on
  some platforms, just outside tolerance); the slack rows then chain every
  cell to the zeroed goal, so no direction is free and the feasible set is
  compact.
* A discrete argmax over paths would be combinatorial; the dual field is what
  makes it one smooth selection with linear constraints.
* Speed, honestly: A* takes 1.5 ms, scipy's HiGHS 20 ms, the SEL argmax about
  4 s. The algorithms are specialised solvers for exactly this LP -- that they
  reach the same field is the point, not a race the argmax could win.
