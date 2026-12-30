# Turing patterns, and the inverse problem through them

Gray–Scott reaction–diffusion: chemical U feeds in at rate `f`, chemical V
eats U and decays at rate `f + k`. The whole simulation is two coupled
recurrences — the Laplacian is one matrix applied on each side — and runs
as a single scan:

```math
\begin{aligned}
U_t&=U_{t-1}+dt\,\big(D_u\,\Delta U_{t-1}-U_{t-1}V_{t-1}^2+f\,(1-U_{t-1})\big),\qquad\Delta U=A\,U+U A \\
V_t&=V_{t-1}+dt\,\big(D_v\,\Delta V_{t-1}+U_{t-1}V_{t-1}^2-(f+k)\,V_{t-1}\big) \\
\mathrm{fit}&=\arg\min_{f,k\ge0}\ \sum_{ij}\Big(\big(U^{f,k}_{W}-U_{T_0+W}\big)_{ij}^2+\big(V^{f,k}_{W}-V_{T_0+W}\big)_{ij}^2\Big),\qquad U^{f,k}_0=U_{T_0},\ \ V^{f,k}_0=V_{T_0}
\end{aligned}
```

```
U[t: 0..T] = U[t-1] + dt (Du (A U[t-1] + U[t-1] A) - U[t-1] * V[t-1]^2 + f (1 - U[t-1]))
V[t: 0..T] = V[t-1] + dt (Dv (A V[t-1] + V[t-1] A) + U[t-1] * V[t-1]^2 - (f + k) V[t-1])
U[0] = U0
V[0] = V0
```

`fit` is the inverse problem: given the pattern at step 2,000 and the
pattern 25 steps later, recover the feed and kill rates by differentiating
**through** the rollout:

```math
\mathrm{fit}=\arg\min_{\theta\in\mathbb R^2,\ \theta\ge0}\ \sum_i\sum_j\Big(\big(U^f_{W,i,j}-U_{T_0+W,i,j}\big)^2+\big(V^f_{W,i,j}-V_{T_0+W,i,j}\big)^2\Big)
```

```
fit = @[th: [2] >= 0] +[i] +[j] ((Uf[W, i, j] - U[T0 + W, i, j])^2
                                 + (Vf[W, i, j] - V[T0 + W, i, j])^2)
  where Uf[t: 0..W] = ... th[0] ...
```

```
python examples/files/turing/run.py           # about 15 s; writes turing.png
```

<img src="turing.png" width="860" alt="Gray-Scott patterns forming over time in three parameter regimes">

* **One scan, 3,500 steps, two 128×128 fields** — about 90 million
  cell-updates per second on a laptop CPU, and reading any snapshot
  `V[t]` afterwards is free (the trajectory is a value).
* **The check is step-for-step.** A plain numpy loop of the same update
  matches the scan after 400 steps to 4e-15 — the scan *is* the loop.
* **The inverse problem lands on the truth.** From two snapshots 25 steps
  apart, L-BFGS through the 25-step rollout recovers `(f, k) =
  (0.0367000000, 0.0649000000)` — ten correct digits in 11 iterations —
  because the rollout is just an expression, and expressions have
  gradients.
* **Three regimes, one program.** Mitosis, coral and solitons differ only
  in the two numbers `(f, k)` passed in as data.
