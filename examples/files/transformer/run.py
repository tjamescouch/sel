"""Train the transformer, check it against the corpus's entropy yardsticks,
sample from it, and (if matplotlib is installed) draw the attention map.

    python examples/files/transformer/run.py          # about 10 s; writes transformer.png
"""
import pathlib
import subprocess
import sys
from collections import Counter

import jax
import numpy as np

import sel

here = pathlib.Path(__file__).parent
if not (here / "markov2.txt").exists():
    subprocess.run([sys.executable, str(here / "make_data.py")], check=True)

p = sel.load(here / "transformer.sel")
C = p["C"]
print(C)
w = p.run("fit")
print(w)

# count-based conditional entropies of the corpus are the yardsticks
s = C.encode((here / "markov2.txt").read_text())


def cond_entropy(order):
    ctx, joint = Counter(), Counter()
    for k in range(order, len(s)):
        c = tuple(int(t) for t in s[k - order:k])
        joint[(c, int(s[k]))] += 1
        ctx[c] += 1
    n = sum(joint.values())
    return -sum(m * np.log(m / ctx[c]) for (c, _), m in joint.items()) / n


loss = float(np.asarray(p.eval("loss")))
h1, h2 = cond_entropy(1), cond_entropy(2)
print(f"held-out loss   {loss:.3f} nats/char")
print(f"bigram optimum  {h1:.3f}  (one token of context is worthless here)")
print(f"order-2 oracle  {h2:.3f}  (beating this would mean the causal mask leaks)")

# sampling is plain Python on the trained model: SEL defines and fits, you drive it
net = p.fn("net")
L = int(np.asarray(p["L"]))
ids = [int(t) for t in s[:L]]
key = jax.random.PRNGKey(0)
for _ in range(120):
    logits = np.asarray(net(np.array(ids[-L:], dtype=np.int32)))[-1]
    key, sub = jax.random.split(key)
    ids.append(int(jax.random.categorical(sub, logits)))
sample = ids[L:]
follow = np.mean([sample[k] == (ids[L + k - 2] + 1) % 4 for k in range(len(sample))])
print("-" * 40)
print(C.decode(ids))
print("-" * 40)
print(f"sampled characters follow the hidden rule (next = two-back + 1) "
      f"{100 * follow:.0f}% of the time; the source does 90%")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed; skipping the picture")

# the attention weights, rebuilt from the trained tensors exactly as the
# program defines them: softmax_j of ((Wq xs_i).(Wk xs_j) - M[i, j]) / sqrt(dk)
Em, P = np.asarray(w["embed0.Em"]), np.asarray(w["posenc0.P"])
Wq, Wk = np.asarray(w["attn0.Wq"]), np.asarray(w["attn0.Wk"])
dk = Wq.shape[0]
future = np.arange(L)[None, :] > np.arange(L)[:, None]


def attn_map(idx):
    xs = Em[idx] + P
    score = ((xs @ Wq.T) @ (xs @ Wk.T).T - 1e9 * future) / np.sqrt(dk)
    e = np.exp(score - score.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


A = np.mean([attn_map(np.asarray(s[k:k + L], dtype=int)) for k in range(3000, 3200)], axis=0)
assert np.max(A[future]) < 1e-12, "the causal mask leaked"

fig, ax = plt.subplots(figsize=(7.4, 6.4), dpi=160)
im = ax.imshow(A, cmap="viridis", vmin=0.0)
# the target after position i is decided by the character two back from the
# TARGET -- which is x[i-1]; the trained head finds exactly that position
for i in range(1, L):
    ax.add_patch(plt.Rectangle((i - 1 - 0.5, i - 0.5), 1, 1, fill=False,
                               edgecolor="white", lw=1.4))
ax.set_xticks(range(L))
ax.set_yticks(range(L))
ax.set_xlabel("attended position j")
ax.set_ylabel("query position i")
ax.set_title("Where attention looks (mean over 200 windows)\n"
             "boxes: the position deciding the next character; future: exactly 0")
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="attention weight")
fig.tight_layout()
fig.savefig(here / "transformer.png")
print(f"wrote {here / 'transformer.png'}")
