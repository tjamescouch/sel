"""Train the transformer, check it against the corpus's entropy yardsticks,
and sample from it.

    python examples/transformer/run.py          # about 10 s; writes the corpus if missing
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
print(p.run("fit"))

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
