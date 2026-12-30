# A transformer learns English in twelve minutes

`stories.sel` is a causal transformer language model -- embeddings, learned
positions, three pre-norm multi-head attention + feed-forward blocks, a
normed softmax head, about 1.4M parameters -- in under 40 lines, trained on
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)
(Eldan & Li 2023) at about 25,000 characters/second on an M3 Ultra CPU, in
float64.

```math
\min_{\theta}\ \mathbb E_{x}\ \tfrac1L\sum_t\mathrm{xent}\big(p_\theta(\cdot\mid x_{\le t}),\ x_{t+1}\big),\qquad\text{attention}=\mathrm{softmax}\Big(\tfrac{q\,k^{ \top}-M}{\sqrt{d_k}}\Big)v,\quad M=10^9\text{ on future positions, }0\text{ elsewhere}
```

```
python examples/files/stories/run.py            # about thirteen minutes; writes stories.png
python examples/files/stories/run.py --quick    # the same pipeline in a few minutes
```

<img src="stories.png" width="860" alt="Held-out loss falling past the n-gram yardsticks, and the same story prompt continued at each checkpoint">

The corpus (22.5 MB, auto-downloaded and checksummed) is the one built so
that small models produce *coherent* English: twelve minutes is enough to
watch the samples pass from noise through words to sentences.

## Attention is a soft selection

`%[j; t] score` weights outcome j by `exp(-score / t)`, so one binder line
is a full attention head -- and the causal mask is nothing but a large score
on the future, which removes it exactly, not approximately:

```math
\begin{aligned}
q_{h,i}&=W_{q,h}\,\mathrm{norm}(\mathit{xs}_i),\qquad k_{h,j}=W_{k,h}\,\mathrm{norm}(\mathit{xs}_j),\qquad v_{h,j}=W_{v,h}\,\mathrm{norm}(\mathit{xs}_j) \\
y_i&=\mathit{xs}_i+\sum_{h=0}^{n_h-1}W_{o,h}\sum_j\frac{e^{(q_{h,i}\cdot k_{h,j}-M_{ij})/\sqrt{d_k}}}{\sum_{j'}e^{(q_{h,i}\cdot k_{h,j'}-M_{ij'})/\sqrt{d_k}}}\,v_{h,j}
\end{aligned}
```

```
attn(dm, dk, nh) ? Wq[nh, dk, dm], Wk[nh, dk, dm], Wv[nh, dk, dm], Wo[nh, dm, dk] = \xs. y
  where q[h, i] = Wq[h] norm(xs[i]),
        k[h, j] = Wk[h] norm(xs[j]),
        v[h, j] = Wv[h] norm(xs[j]),
        y[i] = xs[i] + +[h: 0..nh-1] Wo[h] E[j ~ %[j; sqrt(dk)] M[i, j] - q[h, i] . k[h, j]] v[h, j]
```

Writing q, k, v once per position in the `where` block (rather than inside
the pairwise expectation) is what keeps the solver's memory linear in
context length times heads, not quadratic times model width.

Training is one line -- the argmin of the expected next-character
cross-entropy over every window of a 21M-character stream, minibatched Adam
drawing 64 fresh windows a step from the lazy window set:

```math
\mathrm{fit}=\arg\min\ \mathbb E_{(x,y)\sim D_{tr}}\ \frac1L\sum_i\mathrm{xent}\big(\mathrm{net}(x)_i,\ y_i\big)
```

```
fit = @ E[(x, y) ~ Dtr] +[i] xent(net(x)[i], y[i]) / L
fit via adam(0.001, 350) batch 64 measure 1024
```

`run.py` calls `fit` six times; the parameter store carries across runs, so
each call is a checkpoint, and the same held-out story opening is continued
at every one.

## The checks

* **The model is exactly the formulas on the page.** `reference.py`
  re-implements the forward pass in plain numpy, straight from the SEL
  text, and the solved parameters give the same held-out loss to ~1e-12
  and the same logits to 1e-9 (`tests/test_stories.py` checks this per
  logit).
* **It beats counting.** Add-alpha-smoothed n-gram models built from the
  full training stream are the classical yardstick; the run asserts the
  transformer's held-out loss lands below the 4-gram model, and the picture
  shows it passing 2-, 3- and 4-gram counts on the way down.

Held-out loss is measured on the last 256k characters of the stream, never
trained on -- a contiguous tail, because random window splits leak almost
every character of a test window into training.

## The same run in float32

`SEL_F32=1 python examples/files/stories/run.py` runs the identical program in
single precision: half the memory (3.3 GB peak instead of 6.2), 1.8 times the
step speed (152 vs 274 ms/step; 7.5 minutes of training against 13), and every
witness stamps `[float32]` so the regime is never silent. The cost,
measured -- same seeds, same data order:

| chars seen | float64 | float32 |
| --- | --- | --- |
| 2.9M | 1.646 | 1.623 |
| 8.6M | 1.099 | 1.110 |
| 11.5M | 1.037 | 1.046 |
| 17.2M | **0.969** | **0.980** |

A consistent ~0.01 nats from mid-run on: gradient round-off acting as a
little extra noise in Adam, not a measurement artifact. Both runs cross the
4-gram yardstick between 8.6M and 11.5M characters, and the samples read
alike. Per minute of wall clock, float32 comes out ahead -- it sees twice
the data in the same time. The independent numpy check still runs (in
float64, from the float32 parameters): agreement lands near 2e-8 instead of
2e-16, which is exactly what single precision costs, made visible.

## Against writing it by hand

The same architecture hand-written in idiomatic JAX -- attention as batched
einsums, [`hand_jax.py`](hand_jax.py) -- steps at 122 ms in float32 and 214
in float64 on this machine; sel steps at 152 and 274, between 1.2 and 1.3
times the hand-written time. Measured 2026-12-21 on an M3 Ultra,
JAX 0.10.2, warm, as the difference between a 250-step and a 50-step run,
by [`step_time.py`](step_time.py).

An earlier version of this page had sel at 124 and 250, level with the
hand-written code. Measured the way it is here, the commit that recorded
those figures steps at 152 ms in float32, so that difference is in how the
step was timed then, which was not recorded, and not in sel. One real
slowdown was found on the way and fixed: the weight vector was split into
its unknowns with one slice each, and the gradient of every slice is a
vector padded to full length (162 and 295 ms a step until it was one split).
`tests/test_flatten_gradient.py` pins that, and `tests/test_contraction.py`
still pins the compiled shape of attention.
