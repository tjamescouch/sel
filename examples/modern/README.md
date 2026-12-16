# modern — tied embeddings, RoPE, grouped-query attention (work in progress)

ChatGPT's challenge: express a Transformer block with tied input/output
embeddings, rotary positional embeddings, and grouped-query attention, to see
whether the abstractions scale past the conventional GPT shown in
`examples/transformer`.

They do — `modern.sel` trains on the order-2 Markov corpus and beats the
bigram bound — but it is not wired into the example galleries yet because of
a known performance problem: tracing/compiling the block costs minutes where
the vanilla transformer takes seconds, and isolation runs show the cost sits
in the RoPE rotation (the split cos/sin tables and half-dimension pairing),
not in GQA's double reduction or the program-defined rms/silu helpers.
Status: under investigation; the formulation here is the one that trains.

- Tied embeddings: `Em` embeds tokens and, applied again at the end
  (`o[i] = Em rms(f[i])`), scores them — one parameter matrix, used twice.
- RoPE: `rc`/`rs` are cos/sin tables from pointwise definitions; queries and
  keys carry split parameter pairs (`Wqa`/`Wqb`, `Wka`/`Wkb`) so the rotation
  is a plain linear combination.
- GQA: query heads are shaped `[groups, repeats]`; key/value projections are
  per-group only, and the soft-selection attention sums over `+[g, r]`.
