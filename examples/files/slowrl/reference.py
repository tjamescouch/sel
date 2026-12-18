"""Independent checks for the slow-pathway example.

  - count-based conditional entropies of the corpus (the yardsticks),
  - a numpy replica of the whole predictor forward pass under a GIVEN
    routing table, rebuilt from the trained tensors exactly as the
    program defines them -- it referees the reward evaluations the
    slow pathway is built on.
"""
from collections import Counter

import numpy as np

L, W, B, K, DK = 24, 4, 4, 6, 8
LAGS = (2, 10)


def encode(text):
    return np.array([ord(c) - ord("a") for c in text], dtype=int)


def cond_entropy(s, lags):
    ctx, joint = Counter(), Counter()
    m = max(lags)
    for k in range(m, len(s)):
        c = tuple(int(s[k - l]) for l in lags)
        joint[(c, int(s[k]))] += 1
        ctx[c] += 1
    n = sum(joint.values())
    return -sum(v * np.log(v / ctx[c]) for (c, _), v in joint.items()) / n


def _softmax(z, axis=-1):
    z = z - z.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def _rms(x):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-6)


def _masks():
    i = np.arange(L)[:, None]
    j = np.arange(L)[None, :]
    M = 1e9 * (j > i)
    Mf = 1e9 * (((j - i) > 0) + ((i - j) >= W))
    in_b = (np.arange(L)[None, :] // B) == np.arange(K)[:, None]
    Mw = 1e9 * (1.0 - in_b)
    has_c = (np.arange(L) >= 2 * B).astype(float)
    return M, Mf, Mw, has_c


def forward(w, PI, idx):
    """Logits [L, V] of the predictor under routing table PI[L, K]."""
    g = lambda n: np.asarray(w[n], dtype=float)
    Em, P = g("embed0.Em"), g("posenc0.P")
    Wq, Wk, Wv = g("mix0.Wq"), g("mix0.Wk"), g("mix0.Wv")
    W1, b1, W2, b2 = g("ffn0.W1"), g("ffn0.b1"), g("ffn0.W2"), g("ffn0.b2")
    Wo = g("out0.Wo")
    M, Mf, Mw, has_c = _masks()

    xs = Em[idx] + P
    xn = _rms(xs)
    qf, kf, vf = xn @ Wq.T, xn @ Wk.T, xn @ Wv.T
    s = qf @ kf.T
    yf = _softmax((s - Mf) / np.sqrt(DK), axis=1) @ vf
    pick = np.stack([_softmax((s - M - Mw[b][None, :]) / np.sqrt(DK), axis=1) @ vf
                     for b in range(K)], axis=1)      # [i, b, dm]
    yc = has_c[:, None] * np.einsum("ib,ibd->id", np.asarray(PI), pick)
    y = xs + yf + yc
    h = y + np.maximum(y @ W1.T + b1, 0.0) @ W2.T + b2
    mu = h.mean(axis=-1, keepdims=True)
    var = h.var(axis=-1, keepdims=True)
    return (h - mu) / np.sqrt(var + 1e-5) @ Wo.T


def admissible(i):
    """Blocks whose span ends strictly before position i."""
    return [b for b in range(K) if (b + 1) * B - 1 < i]


def oracle_block(i):
    """The block holding the far source for the target at slot i:
    y[i] is the token AFTER position i, so its lag-10 source sits at
    j = i - 9 (the query-vs-target offset)."""
    return (i - 9) // B if i >= 9 else -1
