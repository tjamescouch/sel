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
\begin{aligned}
y_i &= x_i + \mathrm{attn}_{j \in (i-W,\,i]}(x_i, x_j) + [\,i\ge B\,]\sum_{b\ \text{finished}} \pi_b(i)\,\mathrm{attn}_{j \in \mathrm{block}\,b}(x_i, x_j) \\
\pi(i)&=\mathrm{softmax}_{b\ \text{finished}}\ q_r(x_i)\cdot k_r(\bar x_b)/\tau_c\qquad\text{(}b\text{ is finished when its last position is before }i\text{)}
\end{aligned}
```

The corpus makes retrieval the whole game: the next character is
$(x_{t-2} + x_{t-10})\ \mathrm{mod}\ 4$ (90%), so either lag alone is
worthless — a bigram model measures 1.386 nats, chance. The window
covers $t-2$; only the coarse machinery can reach $t-10$.

```
python examples/files/router/run.py          # ~30 s; writes router.png
```

<img src="router.png" width="900" alt="Left: the routing distribution over blocks per query position, exactly one-hot, on the block holding the far source at 9 of 15 reachable positions. Right: held-out loss bars; routing 0.953 nats, pooling 1.066, dense attention still on the 1.386 plateau at this seed and budget.">

**What is checked** (`run.py`, pinned in `tests/test_router.py`):

- The yardsticks are measured from the corpus, not assumed: bigram
  entropy 1.386 (chance), exact two-lag oracle 0.345.
- Routing beats pooling on **3 of 3 seeds**, each pair measured:
  routing 0.87–0.97 nats held-out against pooling 1.00–1.02 (the test
  trains both per seed and pins the margin), while the same-budget
  dense baseline is still on the plateau at this seed (across seeds it
  escapes sometimes; routing escaped every time we pinned). Pooling is
  below chance too — it is the bottleneck, not a failure.
- The trained router is **already hard**: forcing the routing
  temperature to top-1 changes the held-out loss by less than 1e-3
  (measured gap 0.00000), so the sub-quadratic read pattern costs
  nothing. Flattening the temperature instead (every admissible
  block weighted alike) costs +0.44 nats, back to chance — measured
  in run.py each run, pinned at > +0.2 — the knob is live.
- The routing map **explains the loss profile position by
  position**. The trained router is binary: at 9 of the 15 positions
  that can reach the far source it puts mass 1.0 on exactly the right
  block (the one holding $j = i-9$ — `windows` pairs `x` with `y`
  shifted by one, so `y[i]`'s lag-10 source is nine back, the
  transformer example's query-vs-target offset), and there the
  per-position loss sits at the oracle (max 0.36). At the positions
  it misses, the far lag is simply unreachable and the loss sits near
  chance (min 1.10). Routing, not capacity, is the whole difference.
- The solved model **is** the maths: an independent numpy forward
  pass, rebuilt from the trained tensors exactly as the program
  defines them, matches the sel network's logits to 1e-15.
