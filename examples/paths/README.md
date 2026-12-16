# Shortest paths

Pathfinding as a selection. Walk a 32x32 grid paying each cell's cost;
`paths.sel` computes the cost-to-goal field twice — as a Bellman value-iteration
recurrence (no selection, like `fbp` in ct), and as one argmax over the field
with an inequality per neighbour: the linear-programming dual of shortest path.
A* and Dijkstra appear as the independent references; they are fast ways of
reaching the same field, not different answers.

```
python examples/paths/run.py          # a few seconds; writes paths.png
```

<img src="paths.png" width="800" alt="Terrain with two walls, the cost-to-goal field from the argmax, and the cells A* and Dijkstra settle">

```sel
V[k: 0..K] = min(V[k-1], c + near(V[k-1]))      -- Bellman, as a recurrence

field = @+[u: [n, n]] mean(u - u[gi, gj])       -- the same field as one argmax
  st u - up(u) <= c, u - dn(u) <= c, u - lf(u) <= c, u - rt(u) <= c
```

* Checks: the recurrence reaches its exact fixed point; it equals Dijkstra to
  0.0; the argmax matches it to 5e-5 and scipy's LP solver (HiGHS) on the same
  dual matches to 0.0; A* agrees with everything exactly while settling 838
  cells to Dijkstra's 993; and walking downhill through the field pays exactly
  `V[start]`.
* The clamped indices in `near` make a border cell its own neighbour, which is
  harmless under `min`.
* Like a transport potential, the dual field is defined up to a constant, so
  the objective reads it relative to the goal; pinning the goal with an
  equality instead leaves a runaway direction (shift everything up) that one
  constraint must hold against the whole field's reward.
* A discrete argmax over paths would be combinatorial; the dual field is what
  makes it one smooth selection with linear constraints.
* Speed, honestly: A* takes 1.5 ms, scipy's HiGHS 20 ms, the SEL argmax about
  4 s. The algorithms are specialised solvers for exactly this LP -- that they
  reach the same field is the point, not a race the argmax could win.
