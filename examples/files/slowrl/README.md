# A slow pathway: routing learned by GRPO from the model's own loss

The [router example](../router/README.md) learns where to look by
backpropagating through a soft routing score. This example removes
that luxury: the routing table is **data** — `PI[i, b]`, how much
query position `i` reads block `b` — and no gradient ever flows
through it. Instead, two learners run on different clocks:

- **fast** — adam trains the predictor (embed, attention, ffn, head)
  under whatever routing it is handed (`slowrl.sel`);
- **slow** — each round, whole routing tables are sampled from a
  policy and scored by the frozen predictor's own held-out
  per-position loss. No labels, no critic, no external reward — the
  only training signal the router ever sees is how well the model it
  feeds can predict. The policy moves by the group-relative clipped
  surrogate (GRPO, in plain numpy in `run.py`).

```math
\theta_{k+1}=\theta_k+\eta\,\frac1G\sum_{g,i}\min\big(\rho\,A_g,\ \mathrm{clip}(\rho,1\pm\epsilon)A_g\big)\nabla_\theta\log\pi_\theta(b_{g,i}\,|\,i),\qquad A_g=\frac{R_g-\bar R}{\mathrm{std}\,R},\quad R_g=-\mathrm{loss}(\text{predictor}\,|\,\text{routing}_g)
```

The corpus is the dual-lag rule, $(x_{t-2}+x_{t-10})\ \mathrm{mod}\ 4$:
either lag alone is worthless, the fine window covers $t-2$, and only
the routed branch can reach $t-10$. That creates a chicken-and-egg
problem the bootstrap has to solve: an untrained predictor makes
every routing look equally bad, so at the start the reward field is
flat and the policy has no gradient. (The predictor itself is never
starved: the soft routing table gives the right block a fifth of the
mass from round 0, and the loss falls even with the policy frozen —
the controlled claim below is about what the policy *update* adds.)

```
python examples/files/slowrl/run.py          # 8 rounds, ~3 min; writes slowrl.png
```

<img src="slowrl.png" width="900" alt="Left: held-out loss per round falling from chance 1.388 to 0.834, with the reward spread starting flat and exploding by round 2, as the loss dives. Right: the final routing policy, its mass tracking the staircase of blocks that hold the far source.">

**What is checked** (`run.py`, pinned in `tests/test_slowrl.py`):

- **The bootstrap is visible in the reward field.** At round 0 the
  group's rewards are flat (std 0.00015 — every sampled routing
  scores the same, because the predictor ignores the routed branch);
  by round 2 the spread has exploded by three orders of magnitude
  (×1352) and the loss dives: the fast pathway made routing
  consequential, and from then on the slow pathway has gradient. The
  checks pin both the flat start (std < 0.01) and the explosion
  (> 25×).
- **What the policy update buys, against a control** (the honest
  form of the claim): the held-out loss falls 1.388 → 0.834 in 8
  rounds — but it falls almost as far with the policy *frozen
  uniform*, because the predictor learns through the soft mixture.
  run.py runs that control every time. The update's own effect is
  concentration: its mass on the block holding the far source rises
  0.31 → 0.41 with admissibility the only structure given, while the
  frozen control's cannot move — pinned as the difference, not the
  fall.
- **The reward evaluations stand on a frozen predictor.** Each
  scoring pass republishes the trained weights through a zero-lr,
  one-step solve; an independent numpy forward pass under a one-hot
  routing table matches the published model's logits to 1e-15.
