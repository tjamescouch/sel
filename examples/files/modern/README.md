# modern — tied embeddings, RoPE, grouped-query attention

ChatGPT's challenge: express a Transformer block with tied input/output
embeddings, rotary positional embeddings, and grouped-query attention, to see
whether the abstractions scale past the conventional GPT shown in
`examples/files/transformer`. They do — and chasing why this block took minutes to
trace uncovered an evaluator-wide fix (where-definitions now evaluate once
per reference context instead of once per reference; see NOTES), after which
the whole example trains in seconds.

The whole block is one module, each feature a line or two:

- **Tied embeddings**: `Em` embeds tokens at the top (`e[i] = Em[x[i]]`) and
  reads the logits out at the bottom (`o[i] = Em rms(f[i])`) — one matrix,
  used twice. The parameter list proves it: there is no unembedding matrix.
- **RoPE**: `rc`/`rs` are cos/sin tables from pointwise definitions, and
  queries and keys carry split parameter pairs (`Wqa`/`Wqb`, `Wka`/`Wkb`) so
  the rotation is a plain linear combination — no complex numbers, no
  slicing tricks.
- **GQA**: query heads are shaped `[groups, repeats]`; key/value projections
  exist per group only, and attention sums over both axes with `+[g, r]`.
- **RMSNorm** and **SwiGLU** are two one-line helper definitions.

Trained on the order-2 Markov corpus from `examples/files/transformer` (the next
character is decided by the character two back, so a bigram model is provably
stuck at ln 4 ≈ 1.386 nats), the block lands between the bounds that make the
result a proof: held-out loss ≈ 0.454, below the bigram optimum and above the
order-2 oracle ≈ 0.356 (the causal mask leaks nothing). One head locks onto
exactly `j = i - 1` — one back from the query, not two: the rule is two back
from the *target*, and the query's own character already sits in the residual
stream, so attention only needs to fetch the one before it.

Checks (`reference.py`, `tests/test_modern.py`):

- a plain-numpy float64 forward pass written from the formulas reproduces
  sel's held-out loss to ~1e-15;
- the parameter set is exactly the tied one;
- RoPE's relative-position property holds: on a constant input every head's
  pre-mask score matrix is Toeplitz (constant diagonals, to 1e-14);
- the loss sits in the (order-2 oracle, bigram optimum) band;
- one head puts over half its held-out attention mass on `j = i - 1`, with
  `argmax_j` exactly `i - 1` for every query.

```math
\begin{aligned}
\mathrm{fit}&=\arg\min\ \mathbb E_{(x,y)\sim D_{\mathrm{tr}}}\ \frac1L\sum_i\mathrm{xent}\big(\mathrm{net}(x)_i,\,y_i\big) \\
a_i&=e_i+\sum_{g,r}W_{o,gr}\sum_j\mathrm{softmax}_j\Big(\frac{\mathit{qa}_{gri}\cdot\mathit{ka}_{gj}+\mathit{qb}_{gri}\cdot\mathit{kb}_{gj}-M_{ij}}{\sqrt{d_k}}\Big)\,w_{gj},\qquad M_{ij}=10^9\,[\,j\gt i\,]
\end{aligned}
```

```
python examples/files/modern/run.py        # trains (~15 s), checks, writes modern.png
```

![modern](modern.png)
