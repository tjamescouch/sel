# Attention that routes: the summary picks the block, exact attention reads it

Mean-pooling a block of tokens into one summary vector is a lossy
bottleneck when the task needs an exact token back — but the same
summary is plenty to decide **where** to look. This example splits the
two jobs: a fine window attends exactly nearby, and a coarse branch
uses pooled block summaries *only in the routing scores*; the values it
retrieves are raw token values, read by exact attention inside the
chosen block. At inference the router is top-1, so a query reads
W + K + B positions instead of L.

```math
y_i = x_i + \mathrm{attn}_{j \in (i-W,\,i]}(x_i, x_j) + \sum_b \pi_b(i)\,\mathrm{attn}_{j \in \mathrm{block}\,b}(x_i, x_j),\qquad \pi(i)=\mathrm{softmax}_b\ q_r(x_i)\cdot k_r(\bar x_b)/\tau_c
```

The corpus makes retrieval the whole game: the next character is
$(x_{t-2} + x_{t-10})\ \mathrm{mod}\ 4$ (90%), so either lag alone is
worthless — a bigram model measures 1.386 nats, chance. The window
covers $t-2$; only the coarse machinery can reach $t-10$.

```
python examples/router/run.py          # ~30 s; writes router.png
```

<img src="router.png" width="900" alt="Left: the routing distribution over blocks per query position, nearly one-hot, tracking the block that holds t-10. Right: held-out loss bars; routing 0.953 nats, pooling 1.066, dense attention still on the 1.386 plateau at this seed and budget.">

**What is checked** (`run.py`, pinned in `tests/test_router.py`):

- The yardsticks are measured from the corpus, not assumed: bigram
  entropy 1.386 (chance), exact two-lag oracle 0.345.
- Routing reaches 0.95 nats held-out — below pooling by 0.11 — and it
  does so on **3 of 3 seeds** (0.85–0.95), while the same-budget dense
  baseline is still on the plateau at this seed (across seeds it
  escapes sometimes; routing escaped every time we pinned).
- The trained router is **already hard**: forcing the routing
  temperature to top-1 changes the held-out loss by less than 1e-3
  (measured gap 0.00000), so the sub-quadratic read pattern costs
  nothing. Flattening the temperature instead costs +0.27 — the knob
  is live.
- A majority of the routing mass (0.57, against 0.25 for uniform)
  lands on the block holding $t-10$. Not all of it, honestly: the
  rule's own recurrence makes other blocks informative too
  ($x_{t-10}$ is itself $(x_{t-12}+x_{t-20})\ \mathrm{mod}\ 4$ most of
  the time), and the router exploits that freedom.
- The solved model **is** the maths: an independent numpy forward
  pass, rebuilt from the trained tensors exactly as the program
  defines them, matches the sel network's logits to 1e-15.
