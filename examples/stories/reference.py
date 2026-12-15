"""The independent reference for the stories example.

Three independent things live here, all plain numpy (float64, no SEL, no JAX):

* the transformer forward pass, written directly from the formulas the SEL
  program states -- run.py and the test check sel's solved model against it
  logit for logit;
* count-based n-gram models with add-alpha smoothing, the classical yardstick
  the transformer has to beat on held-out text;
* corpus normalisation and sampling, shared by run.py and the test.
"""
import numpy as np

# fold the handful of typographic characters so the vocabulary is plain ASCII;
# <|endoftext|> marks story boundaries and becomes a blank line
FOLD = {"“": '"', "”": '"', "\x93": '"', "\x94": '"',
        "‘": "'", "’": "'", "\x92": "'", "`": "'",
        "–": "-", "—": "-", "…": "...",
        "é": "e", "ñ": "n"}


def normalize(raw):
    for a, b in FOLD.items():
        raw = raw.replace(a, b)
    return "\n\n".join(s.strip() for s in raw.split("<|endoftext|>"))


# ---------------------------------------------------------------- the forward pass

def layernorm(x):
    mu = x.mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)


def softmax(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def forward(params, x):
    """Logits (L, V) for one window of token ids (L,), from the solved
    parameters -- the same modules the SEL program composes:
    embed >> posenc >> [attn >> ffn]* >> out."""
    h = params["embed0.Em"][x] + params["posenc0.P"]
    L = h.shape[0]
    future = np.triu(np.ones((L, L), dtype=bool), 1)
    b = 0
    while f"attn{b}.Wq" in params:
        Wq, Wk, Wv, Wo = (params[f"attn{b}.{n}"] for n in ("Wq", "Wk", "Wv", "Wo"))
        dk = Wq.shape[1]
        n = layernorm(h)
        q = np.einsum("hkd,id->hik", Wq, n)
        k = np.einsum("hkd,jd->hjk", Wk, n)
        v = np.einsum("hkd,jd->hjk", Wv, n)
        # %[j; sqrt(dk)] M[i,j] - q.k  weighs j by exp((q.k - M) / sqrt(dk))
        s = (np.einsum("hik,hjk->hij", q, k) - 1e9 * future) / np.sqrt(dk)
        att = np.einsum("hij,hjk->hik", softmax(s), v)
        h = h + np.einsum("hdk,hik->id", Wo, att)
        W1, b1, W2, b2 = (params[f"ffn{b}.{n}"] for n in ("W1", "b1", "W2", "b2"))
        h = h + np.maximum(layernorm(h) @ W1.T + b1, 0.0) @ W2.T + b2
        b += 1
    return layernorm(h) @ params["out0.Wo"].T


def loss(params, X, Y):
    """Mean next-character cross-entropy (nats) over windows X against Y."""
    total = 0.0
    for x, y in zip(X, Y):
        logits = forward(params, x)
        m = logits.max(-1, keepdims=True)
        logp = logits - m - np.log(np.exp(logits - m).sum(-1, keepdims=True))
        total += -logp[np.arange(len(y)), y].mean()
    return total / len(X)


def sample(params, prompt_ids, n, rng, temperature=0.8):
    """Continue a full-window prompt by n characters."""
    L = params["posenc0.P"].shape[0]
    ids = list(prompt_ids)
    for _ in range(n):
        logits = forward(params, np.asarray(ids[-L:], dtype=np.int32))[-1]
        p = softmax(logits / temperature)
        ids.append(int(rng.choice(len(p), p=p)))
    return ids[len(prompt_ids):]


# ---------------------------------------------------------------- n-gram yardsticks

def ngram_loss(train_ids, test_ids, order, vocab, alpha=0.1):
    """Held-out cross-entropy (nats/char) of an order-n count model with
    add-alpha smoothing: the classical baseline the transformer must beat.
    Each (n+1)-gram is coded as one base-V integer; its context is the same
    code with the last digit dropped, so counting is two np.unique calls."""

    def codes(ids):
        w = np.lib.stride_tricks.sliding_window_view(ids, order + 1).astype(np.int64)
        return w @ (vocab ** np.arange(order, -1, -1, dtype=np.int64))

    def count(uniq, counts, q):
        k = np.searchsorted(uniq, q)
        k = np.clip(k, 0, len(uniq) - 1)
        return np.where(uniq[k] == q, counts[k], 0)

    jc = codes(train_ids)
    ju, jn = np.unique(jc, return_counts=True)
    cu, cn = np.unique(jc // vocab, return_counts=True)
    tq = codes(test_ids)
    nats = -np.log((count(ju, jn, tq) + alpha)
                   / (count(cu, cn, tq // vocab) + alpha * vocab))
    return float(nats.mean())
