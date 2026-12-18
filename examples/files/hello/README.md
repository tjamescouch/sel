# Hello, world: Shakespeare, one character at a time

`shakespeare.sel` is a complete training run in seven lines: load the
tiny-shakespeare corpus, window it into (character, next character) pairs,
declare a bigram module, fit it with minibatched Adam, measure held-out loss.

```math
\min_{W}\ \mathbb{E}_{(c,\,c')\sim D_{\mathrm{tr}}}\ \mathrm{xent}\big(W_{c},\,c'\big)
```

```
C     = corpus("tinyshakespeare")
V     = vocab(C)
D     = windows(C, 1)
bigram(v) ? Wt[v, v] = \c. Wt[c]
model = bigram(V)
fit   = @ E[(x, y) ~ Dtr] xent(model x, y)
fit   via adam(0.05, 3000) batch 1024
```

```
python examples/files/hello/run.py            # bigram (about 10 s); writes hello.png
python examples/files/hello/run.py --mlp      # 8-character context MLP (about 25 s)
```

The trained model *is* a picture — a 65x65 table of P(next | this). English
shows up in it: the bright `q -> u` pixel, the heavy space column, vowels
glowing after almost everything, `\n` followed by capitals (speaker names):

<img src="hello.png" width="760" alt="The learned bigram transition matrix P(next character | this character), log color scale">

`run.py` also reports held-out cross-entropy against the uniform-vocabulary
yardstick and samples 300 characters of pseudo-Shakespeare by driving the
trained model from plain Python — SEL defines and fits; you drive it.
