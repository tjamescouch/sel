"""Train the modern block (tied embeddings, RoPE, grouped-query attention)
on the order-2 Markov corpus, check it against a plain-numpy forward pass and
the information-theoretic bounds, and draw what the heads learned (modern.png).

    python examples/files/modern/run.py              # writes modern.png
    python examples/files/modern/run.py --no-plot
"""
import pathlib
import subprocess
import sys
import time
from collections import Counter

import numpy as np

import reference
import sel

here = pathlib.Path(__file__).parent


def cond_entropy(s, order):
    ctx, joint = Counter(), Counter()
    for k in range(order, len(s)):
        c = tuple(int(t) for t in s[k - order:k])
        joint[(c, int(s[k]))] += 1
        ctx[c] += 1
    n = sum(joint.values())
    return -sum(m * np.log(m / ctx[c]) for (c, _), m in joint.items()) / n


def solve():
    if not (here / "markov2.txt").exists():
        subprocess.run([sys.executable, str(here / "make_data.py")], check=True)
    t0 = time.time()
    p = sel.load(here / "modern.sel")
    w = p.run("fit")
    loss = float(np.asarray(p.eval("loss")))
    print(f"[{time.time() - t0:.1f} s]  train {w.objective:.4f}  held-out {loss:.4f}")
    params = {k: np.asarray(w[k]) for k in w.values}
    return p, w, params, loss


def mean_attention(params, X, L):
    """Mean held-out attention per (group, repeat) head."""
    dk = params["modern0.Wv"].shape[1]
    att_sum = None
    for x in X[:: max(1, len(X) // 128)]:
        sc = reference.scores(params, x)
        future = np.triu(np.ones((L, L), dtype=bool), 1)
        a = reference.softmax((sc - 1e9 * future) / np.sqrt(dk))
        att_sum = a if att_sum is None else att_sum + a
    return att_sum / att_sum.sum(-1, keepdims=True).clip(1e-12)


def check(p, w, params, loss):
    ids = p["C"].encode((here / "markov2.txt").read_text())
    h1, h2 = cond_entropy(ids, 1), cond_entropy(ids, 2)

    # 1. the numpy forward pass, written from the formulas, agrees exactly
    L = int(np.asarray(p["L"]))
    X, Y = reference.test_windows(ids, L)
    ref = reference.loss(params, X, Y)
    gap = abs(ref - loss)
    assert gap < 1e-8, gap
    print(f"numpy forward parity       {gap:.1e}")

    # 2. the embedding really is tied: one matrix embeds and reads out
    names = sorted(k.split(".", 1)[1] for k in params)
    assert names == ["Em", "W1", "W2", "W3", "Wka", "Wkb", "Wo", "Wqa", "Wqb", "Wv"], names
    print("tied parameter set         ok (no separate unembedding)")

    # 3. RoPE's relative-position property: on a constant input the pre-mask
    # scores depend only on i - j (a Toeplitz matrix per head)
    s = reference.scores(params, np.zeros(L, dtype=int))
    spread = max(float(np.ptp(np.diagonal(s, d, -2, -1), axis=-1).max())
                 for d in range(-(L - 1), L))
    assert spread < 1e-8 * (1 + float(np.ptp(s))), spread
    print(f"RoPE Toeplitz property     {spread:.1e}")

    # 4. the learning band: beating the bigram optimum proves the model uses
    # the character two back from its PREDICTION -- one back from the query,
    # whose own character already sits in the residual stream; beating the
    # order-2 oracle would mean the mask leaks
    assert loss < h1 - 0.1, (loss, h1)
    assert h2 - 0.05 < loss < h2 + 0.25, (loss, h2)
    print(f"learning band              h2 {h2:.3f} < loss {loss:.3f} < h1 {h1:.3f}")

    # 5. one head locks onto j = i - 1 (NOT i - 2: the rule is two back from
    # the target, so one back from the query)
    att = mean_attention(params, X, L)
    mass1 = [(float(np.mean([att[g, r, i, i - 1] for i in range(1, L)])), g, r)
             for g in range(att.shape[0]) for r in range(att.shape[1])]
    best, g, r = max(mass1)
    assert best > 0.5, mass1
    assert all(int(np.argmax(att[g, r, i])) == i - 1 for i in range(1, L))
    print(f"locked head                (g={g}, r={r}) puts {best:.0%} of its mass on j = i-1")
    return h1, h2, X, att


def draw(params, loss, h1, h2, att):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.style.use("dark_background")

    L = att.shape[-1]
    ng, nr = att.shape[:2]

    fig = plt.figure(figsize=(9.6, 4.6), dpi=170)
    grid = fig.add_gridspec(ng, nr + 2, width_ratios=[1] * nr + [0.18, 1.5],
                            wspace=0.12, hspace=0.35)
    for g in range(ng):
        for r in range(nr):
            ax = fig.add_subplot(grid[g, r])
            ax.imshow(att[g, r], cmap="magma", vmin=0)
            ax.plot(np.arange(L) - 1, np.arange(L), lw=0.7, color="#48cae4", alpha=0.8)
            ax.set_title(f"group {g}, head {r}", fontsize=8)
            ax.set_xticks([]), ax.set_yticks([])
            if r == 0:
                ax.set_ylabel("query i", fontsize=7)
            ax.set_xlabel("key j", fontsize=7)
    ax = fig.add_subplot(grid[:, nr + 1])
    bars = [("bigram\noptimum", h1, "0.35"), ("modern\nblock", loss, "#e76f51"),
            ("order-2\noracle", h2, "0.65")]
    ax.bar([b[0] for b in bars], [b[1] for b in bars], color=[b[2] for b in bars], width=0.62)
    ax.axhline(h1, color="0.35", lw=0.8, ls="--")
    ax.axhline(h2, color="0.65", lw=0.8, ls="--")
    ax.set_ylabel("held-out loss (nats)", fontsize=9)
    ax.text(0.97, 0.80, "below the bigram bound:\nattention reaches one back\n(the query itself is the other half)",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="0.75")
    ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("tied embeddings + RoPE + grouped-query attention on an order-2 Markov "
                 "corpus -- cyan marks j = i - 1", fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(here / "modern.png")
    print("wrote modern.png")


if __name__ == "__main__":
    p, w, params, loss = solve()
    h1, h2, X, att = check(p, w, params, loss)
    if "--no-plot" not in sys.argv:
        draw(params, loss, h1, h2, att)
