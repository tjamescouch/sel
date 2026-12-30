# The swarm crossing

24 agents fly from a ring to the almost-opposite point of the ring. Straight
lines would all meet in the middle; the separation constraint turns the
crossing into a vortex. The whole flight plan is one unknown, and the
constraints say the story — start here, end there, keep apart:

```math
\min_{p}\ \tfrac1N\sum_{t,i}\Big(\|p_{t+1,i}-p_{t,i}\|^2+\lambda\,\|p_{t+1,i}-2p_{t,i}+p_{t-1,i}\|^2\Big)\ \ \text{s.t.}\ \ p_0=P_0,\ p_T=P_1,\ \|p_{t,i}-p_{t,j}\|^2\ge d_{\min,ij}^2\ \ (d_{\min,ii}=0)
```

```
traj = @[p: [T1, N, 2]] ((+[t] +[i] +[d] (p[t+1, i, d] - p[t, i, d])^2)
         + lam (+[t] +[i] +[d] (p[t+1, i, d] - 2 p[t, i, d] + p[t-1, i, d])^2)) / N
  st p[0, i, d] = P0[i, d],
     p[T, i, d] = P1[i, d],
     +[d] (p[t, i, d] - p[t, j, d])^2 >= dmin2[i, j]
```

```
python examples/files/swarm/run.py            # about 20 s; writes swarm.png
```

<img src="swarm.png" width="860" alt="24 agents weaving into a vortex, and the closest-pair distance pinned at dmin">

* **A constraint with three free indices holds everywhere.** The separation
  line quantifies over `(t, i, j)` by itself: (T+1) N(N-1)/2 = 15,732
  distinct pairwise constraints, handed to the solver as 32,832 inequality
  rows (every ordered pair, plus the switched-off diagonal), plus the 96
  endpoint equalities, on 2,736 unknowns, solved by
  the augmented Lagrangian in a few seconds. `dmin2[i, j] = dmin^2 (1 - I)`
  switches the diagonal off — data doing the work of a quantifier guard.
* **The constraint is exactly active.** Through the whole crossing the
  closest pair sits on `dmin` to 8e-10 — the right panel — while straight
  lines would close to 0.008.
* **The check is a different solver.** A small instance of the same program
  (8 agents) is handed to scipy's SLSQP, which reaches the same objective to
  nine digits from the same straight-line start.
* **Infeasible asks fail honestly.** Ask for `dmin` larger than the spacing
  of the ring the agents start on and the witness reports NOT converged with
  the violation stuck — the problem, not the solver, is the story.
