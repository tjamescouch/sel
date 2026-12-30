# A causal transformer LM in 30 lines of SEL

`transformer.sel` is a complete causal transformer language model: embedding,
learned positional encoding, one attention block with learned Q/K/V, a
residual feed-forward block, layer norm, and a softmax head, trained with
minibatched Adam on next-character prediction.

```math
\begin{aligned}
\mathrm{fit}&=\arg\min\ \mathbb E_{(x,y)\sim D_{\mathrm{tr}}}\ \frac1L\sum_i\mathrm{xent}\big(\mathrm{net}(x)_i,\,y_i\big) \\
\mathrm{net}&=\mathrm{out}(16,V)\circ\mathrm{ffn}(16,32)\circ\mathrm{attn}(16,8)\circ\mathrm{posenc}(L,16)\circ\mathrm{embed}(V,16)
\end{aligned}
```

```
python examples/files/transformer/run.py       # about 10 s on a laptop CPU; writes transformer.png
```

<img src="transformer.png" width="640" alt="The trained attention map: each query attends to the one position that decides its next character, and the future is exactly zero">

The map above is rebuilt from the trained tensors exactly as the program
defines attention. The head discovers, on its own, the single position that
decides each next character (white boxes), and the triangle above the
diagonal is *exactly* zero — the `1e9` mask score removes the future, it
does not merely discourage it.

## The causal mask is just a score

Attention in SEL is an expectation under a soft selection:

```math
y_i=\mathit{xs}_i+\sum_j\frac{e^{(W_q\mathit{xs}_i\,\cdot\,W_k\mathit{xs}_j-M_{ij})/\sqrt{d_k}}}{\sum_{j'}e^{(W_q\mathit{xs}_i\,\cdot\,W_k\mathit{xs}_{j'}-M_{ij'})/\sqrt{d_k}}}\,W_v\mathit{xs}_j
```

```
attn(dm, dk) ? Wq[dk, dm], Wk[dk, dm], Wv[dm, dm] = \xs. y
  where y[i] = xs[i] + E[j ~ %[j; sqrt(dk)] M[i, j] - (Wq xs[i]) . (Wk xs[j])] (Wv xs[j])
```

`%[j; t] score` weights outcome j by `exp(-score / t)`, so masking the future
needs no feature at all -- a huge score removes a position exactly:

```math
M_{ij}=10^9\,\big[\,\mathrm{pos}_j-\mathrm{pos}_i\gt0\,\big]
```

```
M[i, j] = 1e9 ((pos[j] - pos[i]) > 0)
```

## The test is a proof

The corpus (`make_data.py`) is an order-2 Markov chain: the next character is
`(two-back + 1) mod 4` with probability 0.9, uniform otherwise. By
construction, one token of context is worthless -- the best any bigram model
can do is ln 4 = 1.386 nats/char -- and two tokens give the order-2 oracle,
about 0.356 nats/char. The held-out loss lands near **0.44**, which proves
two things at once:

* it **beats the bigram optimum** by a wide margin, so attention really
  reaches two positions back;
* it **does not beat the order-2 oracle** -- and since every target sits
  inside the input window, beating the oracle is exactly what a leaking
  causal mask would look like.

`run.py` also samples from the trained model and reports how often the
sample obeys the hidden rule (about 90%, like the source).

## It compiles

`sel compile examples/files/transformer/transformer.sel -o t.py` produces
standalone JAX whose full training run reproduces the interpreter exactly
(`tests/test_transformer.py` checks this differentially).
