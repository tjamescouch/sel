"""The independent reference for the modern-block example: the forward pass
in plain numpy (float64, no SEL, no JAX), written directly from the formulas
the SEL program states -- tied embeddings, rotary positions, grouped-query
attention, RMSNorm, SwiGLU -- plus the window split and the RoPE
relative-position property."""
import numpy as np


def rms(x):
    return x / np.sqrt((x ** 2).mean(-1, keepdims=True) + 1e-6)


def silu(x):
    return x / (1 + np.exp(-x))


def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def rope_tables(L, dk):
    """cos/sin tables (L, dk/2): theta[i, m] = i * 10000^(-2m/dk)."""
    freq = np.exp(-np.log(10000.0) * np.linspace(0.0, (dk - 2) / dk, dk // 2))
    theta = np.arange(L)[:, None] * freq[None, :]
    return np.cos(theta), np.sin(theta)


def scores(params, x):
    """Pre-mask attention scores (g, r, i, j) -- the RoPE property check
    reads these: on a constant input they depend only on i - j."""
    Em = params["modern0.Em"]
    Wqa, Wqb = params["modern0.Wqa"], params["modern0.Wqb"]
    Wka, Wkb = params["modern0.Wka"], params["modern0.Wkb"]
    dk = 2 * Wqa.shape[2]
    u = rms(Em[x])
    L = u.shape[0]
    rc, rs = rope_tables(L, dk)
    q1 = np.einsum("grkd,id->grik", Wqa, u)
    q2 = np.einsum("grkd,id->grik", Wqb, u)
    k1 = np.einsum("gkd,jd->gjk", Wka, u)
    k2 = np.einsum("gkd,jd->gjk", Wkb, u)
    qa, qb = rc * q1 - rs * q2, rs * q1 + rc * q2
    ka, kb = rc * k1 - rs * k2, rs * k1 + rc * k2
    return np.einsum("grik,gjk->grij", qa, ka) + np.einsum("grik,gjk->grij", qb, kb)


def forward(params, x):
    """Logits (L, V) for one window of token ids (L,)."""
    Em = params["modern0.Em"]
    Wv, Wo = params["modern0.Wv"], params["modern0.Wo"]
    W1, W3, W2 = params["modern0.W1"], params["modern0.W3"], params["modern0.W2"]
    dk = Wv.shape[1]
    e = Em[x]
    u = rms(e)
    L = e.shape[0]
    s = scores(params, x)
    future = np.triu(np.ones((L, L), dtype=bool), 1)
    # %[j; sqrt(dk)] M[i,j] - score  weighs j by exp((score - M) / sqrt(dk))
    att = softmax((s - 1e9 * future) / np.sqrt(dk))
    v = np.einsum("gkd,jd->gjk", Wv, u)
    a = e + np.einsum("grdk,grik->id", Wo, np.einsum("grij,gjk->grik", att, v))
    ua = rms(a)
    f = a + (silu(ua @ W1.T) * (ua @ W3.T)) @ W2.T
    return rms(f) @ Em.T              # tied: the embedding reads the logits out


def loss(params, X, Y):
    """Mean next-character cross-entropy (nats) over the windows."""
    total = 0.0
    for x, y in zip(X, Y):
        logits = forward(params, x)
        m = logits.max(-1, keepdims=True)
        logp = logits - m - np.log(np.exp(logits - m).sum(-1, keepdims=True))
        total += -logp[np.arange(len(y)), y].mean()
    return total / len(X)


def test_windows(ids, L, frac=0.9):
    """The held-out windows, mirroring sel's contiguous WindowSet split."""
    ids = np.asarray(ids)
    n = len(ids) - L
    cut = int(round(frac * n))
    starts = np.arange(cut, n)
    X = np.stack([ids[w:w + L] for w in starts])
    Y = np.stack([ids[w + 1:w + L + 1] for w in starts])
    return X, Y
