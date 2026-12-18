"""Independent checks for the routed-attention example.

Three instruments, none of them sel:
  - count-based conditional entropies of the corpus (the yardsticks:
    what a bigram model, the exact two-lag oracle, can possibly do),
  - a numpy replica of the ENTIRE route network forward pass, rebuilt
    from the trained tensors exactly as the program defines them,
  - the routing map read off that replica (where does the router send
    each query position, averaged over held-out windows).
"""
from collections import Counter

import numpy as np

L, W, B, K, DK = 24, 4, 4, 6, 8
LAGS = (2, 10)


def encode(text):
    return np.array([ord(c) - ord("a") for c in text], dtype=int)


def cond_entropy(s, lags):
    """Exact entropy of the corpus given these lag values."""
    ctx, joint = Counter(), Counter()
    m = max(lags)
    for k in range(m, len(s)):
        c = tuple(int(s[k - l]) for l in lags)
        joint[(c, int(s[k]))] += 1
        ctx[c] += 1
    n = sum(joint.values())
    return -sum(v * np.log(v / ctx[c]) for (c, _), v in joint.items()) / n


# ------------------------------------------------- numpy route forward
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
    bend = (np.arange(K) + 1) * B - 1
    Mc = 1e9 * (bend[None, :] >= np.arange(L)[:, None])
    in_b = (np.arange(L)[None, :] // B) == np.arange(K)[:, None]
    Mw = 1e9 * (1.0 - in_b)
    has_c = (np.arange(L) >= B).astype(float)
    return M, Mf, Mc, in_b.astype(float), Mw, has_c


def route_forward(w, idx):
    """Logits [L, V] of the route net, from the witness tensors alone."""
    g = lambda n: np.asarray(w[n], dtype=float)
    Em, P = g("embed0.Em"), g("posenc0.P")
    Wq, Wk, Wv = g("route0.Wq"), g("route0.Wk"), g("route0.Wv")
    Wqr, Wkr = g("route0.Wqr"), g("route0.Wkr")
    tc = np.sqrt(DK) * np.exp(float(g("route0.log_tc")[0]))
    W1, b1, W2, b2 = g("ffn0.W1"), g("ffn0.b1"), g("ffn0.W2"), g("ffn0.b2")
    Wo = g("out0.Wo")
    M, Mf, Mc, in_b, Mw, has_c = _masks()

    xs = Em[idx] + P
    xn = _rms(xs)
    qf, kf, vf = xn @ Wq.T, xn @ Wk.T, xn @ Wv.T
    s = qf @ kf.T                                   # [i, j]
    yf = _softmax((s - Mf) / np.sqrt(DK), axis=1) @ vf
    # within-block exact reads, one per (i, b)
    pick = np.stack([_softmax((s - M - Mw[b][None, :]) / np.sqrt(DK), axis=1) @ vf
                     for b in range(K)], axis=1)    # [i, b, dm]
    xc = _rms((in_b @ xn) / B)                      # [b, dm]
    r = _softmax(((xn @ Wqr.T) @ (xc @ Wkr.T).T - Mc) / tc, axis=1)   # [i, b]
    yc = has_c[:, None] * np.einsum("ib,ibd->id", r, pick)
    y = xs + yf + yc
    h = y + np.maximum(y @ W1.T + b1, 0.0) @ W2.T + b2
    mu = h.mean(axis=-1, keepdims=True)
    var = h.var(axis=-1, keepdims=True)
    return (h - mu) / np.sqrt(var + 1e-5) @ Wo.T


def route_map(w, s, starts):
    """Mean routing distribution pi(b | i) over the windows s[k:k+L]."""
    g = lambda n: np.asarray(w[n], dtype=float)
    Em, P = g("embed0.Em"), g("posenc0.P")
    Wqr, Wkr = g("route0.Wqr"), g("route0.Wkr")
    tc = np.sqrt(DK) * np.exp(float(g("route0.log_tc")[0]))
    _, _, Mc, in_b, _, _ = _masks()
    out = np.zeros((L, K))
    for k in starts:
        xn = _rms(Em[s[k:k + L]] + P)
        xc = _rms((in_b @ xn) / B)
        out += _softmax(((xn @ Wqr.T) @ (xc @ Wkr.T).T - Mc) / tc, axis=1)
    return out / len(starts)


def oracle_block(i):
    """The block holding the far source for the target at slot i.

    windows(C, L) pairs x with y shifted by one, so y[i] is the corpus
    token AFTER position i: its lag-10 source sits at j = i - 9 (the
    transformer example's query-vs-target offset, same lesson)."""
    return (i - 9) // B if i >= 9 else -1
